"""Freeze one probe and calibration threshold for a later independent set."""
from dataclasses import asdict
import numpy as np

from .analysis import choose_threshold
from .config import ProbeConfig
from .features import load_table
from .io import read_json, write_json
from .probes import LinearProbe, MLPProbe, make_features, validate_rows


def _split_questions(question_ids, candidate_ids, cfg):
    """Deterministically split all development questions and keep candidates in both parts."""
    ids = list(sorted(question_ids))
    if len(ids) < 3 or len(candidate_ids) < 2:
        raise ValueError("Independent training needs at least three questions and two candidate-bearing questions")
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(ids)
    n_val = min(len(ids) - 1, max(1, round(len(ids) * cfg.inner_val_fraction)))
    validation = set(ids[:n_val])
    training = set(ids[n_val:])
    # Calibration must observe at least one candidate, and fitting must retain
    # one as well. Swaps are deterministic because ids were shuffled above.
    if not validation & candidate_ids:
        qid = next(q for q in sorted(training & candidate_ids))
        other = sorted(validation)[0]
        training.remove(qid)
        validation.remove(other)
        training.add(other)
        validation.add(qid)
    if not training & candidate_ids:
        qid = next(q for q in sorted(validation & candidate_ids))
        other = sorted(training)[0]
        validation.remove(qid)
        training.remove(other)
        validation.add(other)
        training.add(qid)
    return training, validation


def train_independent(rows, full, feature_type, cfg, out_path, *, table_hash=None):
    """Fit on a frozen development split and save a single deployable model.

    The saved format intentionally matches ``predict.py``.  A prediction file
    made from this artifact can therefore be passed to the normal replay and
    policy comparison commands, while the development-ID guard prevents
    accidental in-sample use.
    """
    validate_rows(rows)
    if feature_type not in ("length", "entropy", "linear", "mlp"):
        raise ValueError(f"Unknown feature type {feature_type}")
    qids = set(full)
    candidates = {row["question_id"] for row in rows}
    if not candidates <= qids:
        raise ValueError("Feature table contains questions outside its manifest")
    training, validation = _split_questions(qids, candidates, cfg)
    x = np.asarray([make_features(row, feature_type, cfg.depth) for row in rows], dtype=np.float32)
    y = np.asarray([row["label"] for row in rows], dtype=np.int64)
    tr = [i for i, row in enumerate(rows) if row["question_id"] in training]
    va = [i for i, row in enumerate(rows) if row["question_id"] in validation]
    if not tr or not va:
        raise ValueError("Independent train and validation splits must both contain candidates")
    probe = MLPProbe(cfg) if feature_type == "mlp" else LinearProbe(cfg)
    probe.fit(x[tr], y[tr], (x[va], y[va]))
    calibration = choose_threshold(
        [rows[i] for i in va], probe.predict_proba(x[va]),
        {qid: full[qid] for qid in validation}, cfg.max_harmful_exit_rate,
    )
    artifact = {
        "feature": feature_type,
        "fold": 0,
        "depth": cfg.depth,
        "threshold": calibration["threshold"],
        "development_ids": sorted(qids),
        "training_ids": sorted(training),
        "validation_ids": sorted(validation),
        "probe_config": asdict(cfg),
        "config": asdict(cfg),
        "calibration": calibration,
        "table_hash": table_hash,
        "protocol": "independent frozen fit + internal validation calibration, no refit",
        "state": probe.state_dict(),
    }
    artifact["mean"] = probe.state.get("mean")
    artifact["scale"] = probe.state.get("scale")
    write_json(out_path, artifact)
    return artifact


def train_independent_table(input_path, out_path, feature_type, cfg):
    rows, full = load_table(input_path)
    meta = read_json(str(input_path) + ".questions.json")
    return train_independent(rows, full, feature_type, cfg, out_path,
                             table_hash=meta.get("table_hash"))

