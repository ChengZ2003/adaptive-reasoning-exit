"""CPU integration across CLI boundaries. Only generation and model loading are scripted."""
from copy import deepcopy
import json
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
    assert len(stats) == 8 and all(s["n"] == 11 for s in stats)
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


def test_incompatible_caches_rejected_before_loading(pipeline, cfg):
    config, source, out, _, _, collect, extract, loads = pipeline
    before = out.read_bytes()
    for field, value in [("prompt", "New {question}"), ("forced_exit_suffix", "\n</think>\n"),
                         ("generation.temperature", .6), ("generation.model_id", "other"),
                         ("candidates.min_gap_tokens", 120)]:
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


def test_nested_samples_and_dataset_boundaries():
    data = [dict(question=str(i), answer=f"work\n#### {i}") for i in range(400)]
    gsm = [list(sample_rows(data, "gsm8k", n, 42)) for n in (5, 30, 300)]
    assert gsm[0] == gsm[1][:5] == gsm[2][:5] and gsm[1] == gsm[2][:30]
    assert all(q["question_id"] == f"gsm8k:train:{q['source_index']}" for q in gsm[2])
    item, = sample_rows([dict(problem="?", answer="2", solution="steps")], "math500", 1, 42)
    assert item["exploratory"] and item["standard_answer"] == "2" and item["answer"] == "steps"
