from pathlib import Path

import pytest

from early_exit import cli
from early_exit.cli import main
from early_exit.config import ExperimentConfig
from early_exit.io import read_jsonl, write_jsonl


def test_config_roundtrip(tmp_path: Path):
    path = tmp_path / "config.json"
    cfg = ExperimentConfig()
    cfg.save(path)
    loaded = ExperimentConfig.load(path)
    assert loaded.to_dict() == cfg.to_dict()


@pytest.mark.parametrize("version", ["rollout-v2", "rollout-v3"])
def test_old_config_requires_a_new_version(tmp_path, version):
    config = tmp_path / "old.json"
    config.write_text('{"version":"' + version + '"}')
    with pytest.raises(ValueError, match="init-config"):
        ExperimentConfig.load(config)


def test_jsonl_roundtrip(tmp_path: Path):
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, [{"question_id": "a", "x": 1}, {"question_id": "b", "x": 2}])
    assert list(read_jsonl(path))[1]["x"] == 2


def test_independent_pilot_presets_and_cache_key(tmp_path):
    path = tmp_path / "gsm.json"
    main(["init-config", "--preset", "gsm8k", "--batch-size", "8", "--forced-batch-size", "16",
          "--out", str(path)])
    gsm = ExperimentConfig.load(path)
    c = gsm.candidates
    assert (c.min_start_tokens, c.min_gap_tokens, c.max_candidates, c.earliest_tokens) == (32, 24, 6, [])
    assert gsm.fixed_budgets == [64, 128, 256, 512]
    assert (gsm.generation.batch_size, gsm.generation.forced_batch_size) == (8, 16)
    key = gsm.rollout_key()
    gsm.fixed_budgets = []
    assert key != gsm.rollout_key()
    main(["init-config", "--preset", "math500", "--out", str(path)])
    math = ExperimentConfig.load(path)
    assert math.generation.max_new_tokens == 4096
    assert math.candidates.max_candidates == 8
    assert math.candidates.earliest_tokens == [96, 224, 416, 704, 1088, 1664, 2560, 3456]
    assert math.fixed_budgets == [256, 512, 1024]


@pytest.mark.parametrize("values", [[0], [-2], [1.5], [True], [64, 64]])
def test_invalid_budgets(values):
    with pytest.raises(ValueError, match="fixed_budgets"):
        ExperimentConfig(fixed_budgets=values)


def test_formal_independent_probe_config():
    cfg = ExperimentConfig().probe.formal_independent()
    assert (cfg.depth, cfg.epochs, cfg.batch_size, cfg.patience,
            cfg.max_harmful_exit_rate, cfg.hidden_dim, cfg.seed) == (
                "all", 100, 32, 10, .1, 32, 42)


def test_reserved_sources_are_exposed_without_running_them():
    from early_exit.data import SOURCES
    assert "gsm8k_test" in SOURCES and "math500_spare" in SOURCES
    assert cli.build_parser().parse_args(["prepare-data", "--dataset", "gsm8k_test",
                                          "--size", "100", "--skip", "0", "--out", "x"]).skip == 0
