"""CPU integration across CLI boundaries. Only generation and model loading are scripted."""
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from early_exit import cli, predict, train
from early_exit.data import sample_rows
from early_exit.features import load_table
from early_exit.io import read_json, read_jsonl, write_jsonl


def run(*args):
    assert cli.main(list(map(str, args))) == 0


@pytest.fixture
def pipeline(tmp_path, cfg, tok, scripted, monkeypatch):
    model_loads = []

    def load(g):
        model_loads.append(g)
        return tok, scripted

    monkeypatch.setattr("early_exit.rollout.load_causal_lm", load)
    monkeypatch.setattr("early_exit.features.load_causal_lm", load)
    config = tmp_path / "config.json"
    cfg.save(config)
    source = tmp_path / "input.jsonl"
    inputs = [dict(question_id=f"gsm8k:train:{i}", question=f"How many? <script>{i}</script>",
                   answer="Natalia sold 48/2 = 24 clips.\n#### 72") for i in range(10)]
    inputs.append(dict(question_id="empty", question="no cues", answer="72"))
    write_jsonl(source, inputs)
    out = tmp_path / "rollouts.jsonl"
    features = tmp_path / "features.jsonl"
    table = tmp_path / "tables" / "train.jsonl"
    collect = ("collect", "--config", config, "--input", source, "--out", out)
    extract = ("extract-features", "--config", config, "--input", out, "--out", features)
    run(*collect, "--limit", 2)
    run(*collect)
    run(*extract, "--limit", 1)
    run(*extract)
    run("candidate-table", "--rollouts", features, "--out", table)
    return config, source, out, features, table, collect, extract, model_loads


def test_cli_end_to_end_oof_and_html(pipeline, tmp_path, cfg):
    config, _, out, features, table, collect, extract, loads = pipeline
    assert len(list(read_jsonl(out))) == len(list(read_jsonl(features))) == 11
    run("pilot-summary", "--rollouts", out, "--out", tmp_path / "pilot.json")
    assert read_json(tmp_path / "pilot.json")["n"] == 11
    with pytest.raises(ValueError, match="extract-features"):
        run("candidate-table", "--rollouts", out, "--out", tmp_path / "wrong.jsonl")
    assert len(loads) == 4
    cfg.probe.hidden_dim = 7
    cfg.probe.max_harmful_exit_rate = .1
    cfg.save(config)
    run(*collect)
    run(*extract)
    assert len(loads) == 4
    data = list(read_jsonl(table))
    assert len(data) == 20 and all("reasoning" not in row and "hidden_states" not in row for row in data)
    write_jsonl(table, data[::-1])
    rows, full = load_table(table)
    assert rows[0]["hidden_states"].shape == (4, 16) and len(full) == 11
    assert "hidden_states" not in list(read_jsonl(features))[0]["candidate_features"][0]
    probes = tmp_path / "probes"
    train.main(["--config", str(config), "--input", str(table), "--out-dir", str(probes), "--save-folds"])
    assert read_json(probes / "train_config.json")["probe"]["hidden_dim"] == 7
    with pytest.raises(ValueError, match="OOF"):
        predict.main(["--input", str(table), "--probe", str(probes / "linear_fold0_probe.json"),
                      "--out", str(tmp_path / "in_sample.jsonl")])
    frozen = tmp_path / "frozen.json"
    run("train-independent", "--input", table, "--feature", "linear", "--out", frozen)
    frozen_artifact = read_json(frozen)
    assert frozen_artifact["training_ids"] and frozen_artifact["validation_ids"]
    assert frozen_artifact["mean"] and frozen_artifact["scale"]
    with pytest.raises(ValueError, match="OOF"):
        run("predict", "--input", table, "--probe", frozen, "--out", tmp_path / "frozen-oof.jsonl")
    formal = tmp_path / "formal.json"
    run("train-independent", "--input", table, "--feature", "linear",
        "--formal-independent", "--out", formal)
    formal_cfg = read_json(formal)["config"]
    assert (formal_cfg["depth"], formal_cfg["epochs"], formal_cfg["batch_size"],
            formal_cfg["patience"], formal_cfg["max_harmful_exit_rate"],
            formal_cfg["hidden_dim"], formal_cfg["seed"]) == ("all", 100, 32, 10, .1, 32, 42)
    mlp = probes / "mlp_oof.jsonl"
    predictions = list(read_jsonl(mlp))
    assert len(predictions) == 20
    assert {p["fold"] for p in predictions} == set(range(5))
    args = ("compare-policies", "--rollouts", features, "--predictions",
            *(probes / f"{name}_oof.jsonl" for name in ("length", "entropy", "linear", "mlp")))
    run(*args, "--out", tmp_path / "one.json")
    write_jsonl(mlp, predictions[::-1])
    run(*args, "--out", tmp_path / "two.json")
    stats = read_json(tmp_path / "one.json")
    assert stats == read_json(tmp_path / "two.json")
    assert len(stats) == 9 and all(s["n"] == 11 for s in stats)
    assert stats[0]["policy"] == "full_native" and stats[0]["accuracy"] == 1
    assert stats[1]["policy"] == "full_short" and stats[1]["accuracy"] == 10 / 11
    assert stats[-1]["threshold"] == "per_fold"
    run(*args, "--threshold", 0, "--out", tmp_path / "fixed.json")
    result = read_json(tmp_path / "fixed.json")[-1]
    assert result["harmful_exit_count"] == 10 and result["full_correct_count"] == 11
    html = tmp_path / "cases.html"
    render = ("failure-html", "--rollouts", features, "--predictions", mlp, "--out", html)
    run(*render)
    run(*render, "--threshold", 0)
    text = html.read_text()
    assert text.count('class="actual-error"') == text.count("<mark>") == 10
    assert "71}" in text and "&lt;script&gt;" in text and "<script>" not in text
    write_jsonl(mlp, predictions[1:])
    with pytest.raises(ValueError, match="Missing"):
        run(*render)


def test_natural_budget_cli_does_not_require_predictions(pipeline, tmp_path):
    rollouts = pipeline[3]
    out = tmp_path / "natural.json"
    run("compare-policies", "--rollouts", rollouts, "--natural-budgets", 64, "--out", out)
    assert any(row["policy"] == "natural_64" for row in read_json(out))


def test_failure_html_matches_policy_counts_and_custom_cutoff(pipeline, tmp_path):
    features = pipeline[3]
    rows = list(read_jsonl(features))[:4]
    records = []
    cases = [("incorrect", .70), ("truncated", .99), ("parse_failed", .98), ("incorrect", .90)]
    for row, (status, score) in zip(rows, cases, strict=True):
        row["forced_answers"][0].update(status=status, truncated=status == "truncated")
        for item in row["forced_answers"]:
            records.append(dict(question_id=row["question_id"], candidate_id=item["candidate_id"],
                                token_index=item["token_index"], cache_key=row["cache_key"],
                                probability=score if item["candidate_id"] == 0 else 1.,
                                feature="mlp", fold=0, threshold=.50))
    source, oof = tmp_path / "cases.jsonl", tmp_path / "oof.jsonl"
    write_jsonl(source, rows)
    write_jsonl(oof, records[::-1])
    html, summary = tmp_path / "failure.html", tmp_path / "policies.json"
    for options, high in [((), 1), (("--high-confidence-threshold", .70), 2)]:
        args = ("--rollouts", source, "--predictions", oof, *options)
        run("compare-policies", *args, "--out", summary)
        run("failure-html", *args, "--out", html)
        stats = read_json(summary)[-1]
        assert stats["threshold"] == "per_fold" and stats["fold_thresholds"] == {"0": .50}
        assert stats["harmful_exit_count"] == 4 and stats["valid_wrong_answer_count"] == 2
        assert stats["high_confidence_wrong_exit_count"] == high
        assert stats["parse_failure_count"] == stats["truncation_count"] == 1
        text = html.read_text()
        assert "全部有害退出 4 例" in text and "有效错答 2 例" in " ".join(text.split())
        assert f"<details open><summary>高置信度错答 · {high} 例</summary>" in text
        assert f"其他有效错答 · {2 - high} 例" in text
        assert "解析失败 · 1 例" in text and "截断 · 1 例" in text
        first_group = text.split("</details>")[0]
        assert first_group.count("<section>") == high
        assert rows[3]["question_id"] in first_group and "首次退出概率 0.9" in first_group
        assert all(row["question_id"] not in first_group for row in rows[1:3])
        assert text.count('class="actual-error"') == 4


def test_incompatible_caches_rejected_before_loading(pipeline, cfg):
    config, source, out, _, _, collect, extract, loads = pipeline
    before = out.read_bytes()
    for field, value in [("prompt", "New {question}"), ("forced_exit_suffix", "\n</think>\n"),
                         ("generation.temperature", .6), ("generation.model_id", "other"),
                         ("candidates.min_gap_tokens", 120), ("fixed_budgets", [64, 128])]:
        changed = deepcopy(cfg)
        name, _, attr = field.rpartition(".")
        setattr(getattr(changed, name) if name else changed, attr, value)
        changed.save(config)
        with pytest.raises(ValueError, match="Incompatible"):
            run(*collect)
        with pytest.raises(ValueError, match="mismatch"):
            run(*extract)
    cfg.save(config)
    inputs = list(read_jsonl(source))
    inputs[0]["answer"] = "74"
    write_jsonl(source, inputs)
    with pytest.raises(ValueError, match="Incompatible"):
        run(*collect)
    assert out.read_bytes() == before and len(loads) == 4


def test_feature_resume_validates_cached_and_pending_dtypes(pipeline, scripted):
    _, _, out, features, _, _, extract, loads = pipeline
    rows = list(read_jsonl(out))
    cached = next(read_jsonl(features))
    write_jsonl(features, [cached])
    before = features.read_bytes()
    previous_loads = len(loads)
    # A previous run extracted the first FP32 row. All pending rows match the new model.
    scripted.bfloat16()
    for row in rows[1:]:
        row["model_dtype"] = str(scripted.dtype)
    write_jsonl(out, rows)
    with pytest.raises(ValueError, match="dtype"):
        run(*extract, "--limit", 1)
    assert len(loads) == previous_loads and features.read_bytes() == before

    # Homogeneous input still has to match the actual model loaded for extraction.
    for row in rows:
        row["model_dtype"] = "torch.float32"
    write_jsonl(out, rows)
    for args in ((), ("--no-resume",)):
        with pytest.raises(ValueError, match="dtype"):
            run(*extract, *args)
        assert features.read_bytes() == before
    scripted.float()
    run(*extract)
    assert len(list(read_jsonl(features))) == len(rows)
    assert next(read_jsonl(features)) == cached


def test_feature_dtype_check_covers_rows_beyond_limit(pipeline, tmp_path):
    _, _, out, _, _, _, extract, loads = pipeline
    rows = list(read_jsonl(out))
    del rows[-1]["model_dtype"]
    write_jsonl(out, rows)
    fresh = tmp_path / "fresh.jsonl"
    previous_loads = len(loads)
    with pytest.raises(ValueError, match="dtype"):
        run(*extract[:-1], fresh, "--limit", 1)
    assert len(loads) == previous_loads and not fresh.exists()


def test_feature_cache_dtype_checked_even_when_complete(pipeline):
    _, _, _, features, _, _, extract, loads = pipeline
    rows = list(read_jsonl(features))
    rows[-1]["model_dtype"] = "torch.float16"
    write_jsonl(features, rows)
    before, previous_loads = features.read_bytes(), len(loads)
    with pytest.raises(ValueError, match="dtype"):
        run(*extract)
    assert features.read_bytes() == before and len(loads) == previous_loads


def test_table_in_symlinked_directory_loads_cached_tensors(pipeline, tmp_path):
    features = pipeline[3]
    target = tmp_path / "nested" / "tables"
    target.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    table = alias / "candidates.jsonl"
    run("candidate-table", "--rollouts", features, "--out", table)
    assert all(not Path(row["tensor_file"]).is_absolute() for row in read_jsonl(table))
    rows, full = load_table(table)
    assert len(rows) == 20 and len(full) == 11


def test_tensor_and_label_misalignment_rejected(pipeline):
    _, _, _, _, table, *_ = pipeline
    rows = list(read_jsonl(table))
    tensor_file = table.parent / rows[0]["tensor_file"]
    original = torch.load(tensor_file, weights_only=True)
    for field, bad in [("candidate_ids", [1, 0]), ("question_id", "other"),
                       ("positions", [0, 1]), ("hidden_states", torch.empty((2, 4, 0))),
                       ("hidden_states", torch.full((2, 4, 16), float("nan"), dtype=torch.float16))]:
        torch.save({**original, field: bad}, tensor_file)
        with pytest.raises(ValueError):
            load_table(table)
    torch.save(original, tensor_file)
    write_jsonl(table, rows[1:])
    with pytest.raises(ValueError, match="changed"):
        load_table(table)


def test_feature_command_does_not_override_config(cfg, tmp_path):
    path = tmp_path / "cfg.json"
    cfg.generation.dtype = "float32"
    cfg.generation.device_map = "cpu"
    cfg.save(path)
    args = cli.build_parser().parse_args(["extract-features", "--input", "a", "--out", "b",
                                          "--config", str(path)])
    assert cli._config_from_args(args) == cfg


def test_generation_and_feature_batch_sizes(tmp_path, cfg, tok, scripted, monkeypatch):
    cfg.generation.batch_size = 8
    cfg.generation.forced_batch_size = 16
    config, source, out, features = [tmp_path / f for f in ("config", "source", "rollouts", "features")]
    cfg.save(config)
    monkeypatch.setattr("early_exit.rollout.load_causal_lm", lambda g: (tok, scripted))
    monkeypatch.setattr("early_exit.features.load_causal_lm", lambda g: (tok, scripted))
    write_jsonl(source, [dict(question_id=str(i), question="x" * (i + 1), answer="72") for i in range(9)])
    run("collect", "--config", config, "--input", source, "--out", out)
    # Two natural checkpoints and one Full-Short continuation per question.
    assert list(map(len, scripted.calls)) == [8, 16, 8, 1, 3]
    sizes = []
    scripted.base_model.register_forward_pre_hook(
        lambda module, args, kwargs: sizes.append(len(kwargs["input_ids"])), with_kwargs=True)
    run("extract-features", "--config", config, "--input", out, "--out", features)
    assert sizes == [8, 1]
    assert all(len(row["candidate_features"]) == 2 for row in read_jsonl(features))


@pytest.mark.parametrize("dataset", ["gsm8k", "math500"])
def test_prepare_data_flexible_sizes(dataset, monkeypatch, tmp_path):
    data = [dict(question="?", problem="?", answer=str(i), solution="steps") for i in range(300)]
    source, out = tmp_path / "fixture.jsonl", tmp_path / "sample.jsonl"
    write_jsonl(source, data)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *args, **kwargs: str(source))
    monkeypatch.setattr("datasets.Dataset.from_parquet", lambda path: data)
    args = ("prepare-data", "--dataset", dataset, "--out", out, "--size")
    for n in (5, 20, 30, 50, 300):
        run(*args, n)
        assert len(list(read_jsonl(out))) == n
    for n in (0, 301):
        with pytest.raises(ValueError, match="sample size"):
            run(*args, n)


def test_nested_samples_and_dataset_boundaries():
    data = [dict(question=str(i), answer=f"work\n#### {i}") for i in range(400)]
    gsm = [list(sample_rows(data, "gsm8k", n, 42)) for n in (5, 30, 300)]
    assert gsm[0] == gsm[1][:5] == gsm[2][:5] and gsm[1] == gsm[2][:30]
    assert all(q["question_id"] == f"gsm8k:train:{q['source_index']}" for q in gsm[2])
    item, = sample_rows([dict(problem="?", answer="2", solution="steps")], "math500", 1, 42)
    assert item["exploratory"] and item["standard_answer"] == "2" and item["answer"] == "steps"


def test_reserved_math_rows_follow_after_development_prefix():
    data = [dict(problem=str(i), answer=str(i), solution="steps") for i in range(300)]
    development = list(sample_rows(data, "math500", 100, 42))
    spare = list(sample_rows(data, "math500_spare", 50, 42, skip=100))
    assert not {row["source_index"] for row in development} & {row["source_index"] for row in spare}
    assert [row["source_index"] for row in spare] == [
        row["source_index"] for row in list(sample_rows(data, "math500", 150, 42))[100:]
    ]
