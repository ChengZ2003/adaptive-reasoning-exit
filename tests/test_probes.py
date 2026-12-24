import json
import numpy as np
import pytest

from early_exit.config import ProbeConfig
from early_exit.probes import (_auc, LinearProbe, MLPProbe, load_probe, make_features,
                               train_oof, validate_rows)


def toy_rows():
    return [dict(question_id=str(i), candidate_id=j, token_index=10 + 5 * j, entropy=1.2,
                 hidden_states=np.array([[k, j] for k in range(4)]), label=j, cache_key=str(i))
            for i in range(10) for j in (0, 1)]


def test_linear_probe_probabilities():
    probe = LinearProbe().fit([[10], [20]], [1, 0])
    p = probe.predict_proba([[10], [20]])
    assert len(p) == 2 and 0 <= p[1] < p[0] <= 1


def test_online_features_and_depth_selection():
    row = toy_rows()[0]
    row.update(generated_length=999, reference_answer="secret", full_correct=True)
    assert make_features(row, "length") == [10]
    assert make_features(row, "entropy") == [1.2]
    assert make_features(row, "linear").tolist() == [3, 0]
    assert make_features(row, "mlp", "0.50").tolist() == [1, 0]
    assert len(make_features(row, "linear", "all")) == 8


def test_auc_ties_and_undefined():
    assert _auc([0, 1, 0, 1], [.5] * 4) == .5
    assert _auc([1, 1], [.5, .6]) is None


@pytest.mark.parametrize("bad", [None, [], [[0]] * 4, [[1, float("nan")]] * 4, [[0, float("inf")]] * 4])
def test_empty_nonfinite_or_inconsistent_hidden_rejected(bad):
    rows = toy_rows()
    rows[-1]["hidden_states"] = bad
    with pytest.raises(ValueError):
        validate_rows(rows)


@pytest.mark.parametrize("field", ["entropy", "hidden_states", "label", "token_index"])
def test_missing_required_feature(field):
    rows = toy_rows()
    del rows[0][field]
    with pytest.raises(ValueError):
        validate_rows(rows)


def test_nonfinite_entropy_and_duplicate_id():
    rows = toy_rows()
    with pytest.raises(ValueError):
        validate_rows(rows + [rows[0]])
    rows[0]["entropy"] = float("inf")
    with pytest.raises(ValueError):
        validate_rows(rows)


@pytest.mark.parametrize("name", ["length", "entropy", "linear", "mlp"])
def test_grouped_oof_complete_and_same_calibrated_model(name, tmp_path):
    rows = toy_rows()
    cfg = ProbeConfig(epochs=3, hidden_dim=4, patience=2)
    full = {str(i): True for i in range(14)}
    preds, metrics = train_oof(rows, name, cfg, full, tmp_path)
    assert metrics["oof_complete"] and {p["fold"] for p in preds} == set(range(5))
    assert all(len({p["fold"] for p in preds if p["question_id"] == str(i)}) == 1 for i in range(10))
    for info in metrics["fold_thresholds"]:
        tr, va, te = map(set, [info["training"], info["validation"], info["held_out"]])
        assert not (tr & va or tr & te or va & te) and tr | va | te == full.keys()
        saved = json.loads((tmp_path / f"{name}_fold{info['fold']}_probe.json").read_text())
        model = load_probe(saved["state"])
        if name == "mlp":
            assert isinstance(model, MLPProbe) and 0 < info["best_epoch"] <= 3
        for row, pred in zip(rows, preds):
            if row["question_id"] in te:
                assert pred["threshold"] == info["threshold"] == saved["threshold"]
                assert pred["probability"] == pytest.approx(model.predict_proba([make_features(row, name)])[0])


def test_probe_json_roundtrip():
    probe = LinearProbe().fit([[0.0], [1.0], [2.0]], [0, 1, 1])
    restored = load_probe(probe.state_dict())
    assert restored.predict_proba([[0.5]]) == probe.predict_proba([[0.5]])


def test_mlp_early_stops_and_scaler_excludes_validation_rows():
    cfg = ProbeConfig(epochs=15, patience=2, learning_rate=.05, seed=11)
    x, y = np.array([[-1.], [1.]], dtype=np.float32), np.array([0, 1])
    validation = (x + np.array([[0.], [1.]]), 1 - y)
    net = MLPProbe(cfg).fit(x, y, validation)
    assert net.state["mean"] == [0.]
    assert net.state["best_epoch"] < cfg.epochs
    assert net.predict_proba(x) == MLPProbe(cfg).fit(x, y, validation).predict_proba(x)


def test_single_class_metrics_are_explicit():
    rows = [dict(row, label=0) for row in toy_rows()]
    _, metrics = train_oof(rows, "linear", ProbeConfig(), {str(i): True for i in range(10)})
    assert metrics["auc"] is None and not metrics["auc_defined"]
    assert all(info["single_class_constant"] == 0 for info in metrics["fold_thresholds"])
