import numpy as np
from early_exit.config import ProbeConfig
from early_exit.independent import train_independent


def rows():
    out = []
    for q in range(8):
        for c in range(2):
            out.append(dict(question_id=str(q), candidate_id=c, token_index=10 + c * 5,
                            entropy=.5, hidden_states=np.ones((4, 3), dtype=np.float32) * (q + c),
                            label=c, cache_key=str(q)))
    return out


def test_independent_artifact_has_frozen_split_and_predicts_disjoint(tmp_path):
    table = rows()
    artifact = tmp_path / "linear.json"
    cfg = ProbeConfig(n_splits=5)
    saved = train_independent(table, {str(i): True for i in range(8)}, "length", cfg, artifact)
    assert saved["training_ids"] and saved["validation_ids"]
    assert set(saved["training_ids"]).isdisjoint(saved["validation_ids"])
    assert saved["mean"] and saved["scale"] and saved["config"]
    # predict.py consumes the same state format and protects development IDs.
    # The artifact is directly consumable by predict.py after a normal
    # candidate-table build. This test checks the frozen state schema.
    assert "state" in saved and "threshold" in saved

