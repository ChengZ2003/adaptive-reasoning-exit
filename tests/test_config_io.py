from pathlib import Path
from early_exit.config import ExperimentConfig
from early_exit.io import read_jsonl, write_jsonl


def test_config_roundtrip(tmp_path: Path):
    path = tmp_path / "config.json"
    cfg = ExperimentConfig()
    cfg.save(path)
    loaded = ExperimentConfig.load(path)
    assert loaded.to_dict() == cfg.to_dict()


def test_jsonl_roundtrip(tmp_path: Path):
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, [{"question_id": "a", "x": 1}, {"question_id": "b", "x": 2}])
    assert list(read_jsonl(path))[1]["x"] == 2
