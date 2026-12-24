from types import SimpleNamespace
from early_exit.probes import LinearProbe, MLPProbe, load_probe, train_oof


def toy_rows():
    return [
        {"question_id": "q1", "label": 1, "generated_length": 10, "entropy": [0.1], "hidden_states": {"0.25": [1.0, 0.0]}},
        {"question_id": "q2", "label": 0, "generated_length": 20, "entropy": [0.9], "hidden_states": {"0.25": [0.0, 1.0]}},
        {"question_id": "q3", "label": 1, "generated_length": 11, "entropy": [0.2], "hidden_states": {"0.25": [1.1, 0.0]}},
        {"question_id": "q4", "label": 0, "generated_length": 19, "entropy": [0.8], "hidden_states": {"0.25": [0.0, 1.1]}},
        {"question_id": "q5", "label": 1, "generated_length": 9, "entropy": [0.1], "hidden_states": {"0.25": [0.9, 0.0]}},
    ]


def test_linear_probe_probabilities():
    rows = toy_rows()
    probe = LinearProbe().fit([[r["generated_length"]] for r in rows], [r["label"] for r in rows])
    p = probe.predict_proba([[10], [20]])
    assert len(p) == 2 and all(0 <= x <= 1 for x in p)


def test_grouped_oof_complete():
    rows = toy_rows()
    cfg = SimpleNamespace(n_splits=5, inner_val_fraction=0.2, max_harmful_exit_rate=0.05, seed=42, hidden_dim=4, epochs=2, learning_rate=0.01)
    oof, metrics = train_oof(rows, "linear", cfg)
    assert metrics["oof_complete"]
    assert all(x["probability"] is not None for x in oof)
    assert {x["fold"] for x in oof} == {0, 1, 2, 3, 4}
    assert all(x["threshold"] is not None for x in oof)


def test_probe_json_roundtrip():
    probe = LinearProbe().fit([[0.0], [1.0], [2.0]], [0, 1, 1])
    restored = load_probe(probe.state_dict())
    assert restored.predict_proba([[0.5]]) == probe.predict_proba([[0.5]])
