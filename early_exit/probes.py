"""Question-grouped OOF. A fold's fitted model is frozen before calibration."""
from copy import deepcopy
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from .analysis import choose_threshold
from .config import DEPTHS, ProbeConfig
from .io import write_json

FEATURES = ("length", "entropy", "linear", "mlp")


def make_features(row, feature_type, depth="1.00"):
    if feature_type == "length":
        return [float(row["token_index"])]
    if feature_type == "entropy":
        return [float(row["entropy"])]
    if feature_type not in ("linear", "mlp"):
        raise ValueError(f"Unknown feature type {feature_type}")
    x = np.asarray(row["hidden_states"])
    return x.reshape(-1) if depth == "all" else x[DEPTHS.index(depth)]


def validate_rows(rows):
    if not rows:
        raise ValueError("Empty training table")
    seen, times = set(), set()
    shape = None
    for row in rows:
        if not {"question_id", "candidate_id", "token_index", "label", "entropy",
                "hidden_states", "cache_key"} <= row.keys():
            raise ValueError("Missing features or labels. Rebuild from extract-features output.")
        qid, cid, t = row["question_id"], row["candidate_id"], row["token_index"]
        if (not qid or not isinstance(cid, int) or cid < 0 or not isinstance(t, int) or t <= 0
                or (qid, cid) in seen or (qid, t) in times or row["label"] not in (0, 1)):
            raise ValueError(f"Invalid or duplicate candidate/label for {qid}")
        seen.add((qid, cid))
        times.add((qid, t))
        x = np.asarray(row["hidden_states"])
        h = row["entropy"]
        if (x.ndim != 2 or x.shape[0] != len(DEPTHS) or not x.shape[1]
                or shape is not None and x.shape != shape or not np.isfinite(x).all()
                or not isinstance(h, (int, float)) or not np.isfinite(h) or h < 0):
            raise ValueError(f"Invalid hidden states or entropy for {qid}/{cid}")
        shape = x.shape


def _auc(y, scores):
    return float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None


class LinearProbe:
    """L2 logistic regression. Export only coefficients and training statistics."""
    def __init__(self, cfg=None):
        self.cfg = cfg or ProbeConfig()
        self.state = {}

    def fit(self, x, y, validation=None):
        scaler = StandardScaler().fit(x)
        self.state = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
        if len(set(y)) == 1:
            self.state["constant"] = int(y[0])
        else:
            clf = LogisticRegression(C=self.cfg.c, max_iter=1000, random_state=self.cfg.seed)
            clf.fit(scaler.transform(x), y)
            self.state.update(weights=clf.coef_[0].tolist(), bias=float(clf.intercept_[0]))
        return self

    def predict_proba(self, x):
        if "constant" in self.state:
            return [float(self.state["constant"])] * len(x)
        z = (np.asarray(x) - self.state["mean"]) / self.state["scale"]
        scores = z @ self.state["weights"] + self.state["bias"]
        return torch.sigmoid(torch.as_tensor(scores)).tolist()

    def state_dict(self):
        return self.state


class MLPProbe(LinearProbe):
    """Small CPU MLP with inner-validation BCE checkpoint selection."""
    def _network(self, width):
        return nn.Sequential(nn.Linear(width, self.cfg.hidden_dim), nn.Tanh(), nn.Linear(self.cfg.hidden_dim, 1))

    def fit(self, x, y, validation):
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        scaler = StandardScaler().fit(x)
        vx, vy = validation
        train = torch.tensor(scaler.transform(x), dtype=torch.float32)
        labels = torch.tensor(y, dtype=torch.float32)
        val = torch.tensor(scaler.transform(vx), dtype=torch.float32)
        targets = torch.tensor(vy, dtype=torch.float32)
        net = self._network(train.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        loss = nn.BCEWithLogitsLoss()
        best, best_epoch, checkpoint = float("inf"), 0, None
        for epoch in range(1, cfg.epochs + 1):
            net.train()
            for ix in torch.randperm(len(train)).split(cfg.batch_size):
                opt.zero_grad()
                loss(net(train[ix]).flatten(), labels[ix]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                score = float(loss(net(val).flatten(), targets))
            if score < best:
                best, best_epoch, checkpoint = score, epoch, deepcopy(net.state_dict())
            if epoch - best_epoch >= cfg.patience:
                break
        if checkpoint is None:
            raise ValueError("No finite validation loss")
        net.load_state_dict(checkpoint)
        self.net = net.eval()
        self.state = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                          hidden_dim=cfg.hidden_dim, best_epoch=best_epoch,
                          layers={k: v.tolist() for k, v in checkpoint.items()})
        return self

    @torch.no_grad()
    def predict_proba(self, x):
        z = (np.asarray(x) - self.state["mean"]) / self.state["scale"]
        return self.net(torch.tensor(z, dtype=torch.float32)).flatten().sigmoid().tolist()


def load_probe(state):
    if "layers" in state:
        probe = MLPProbe(ProbeConfig(hidden_dim=state["hidden_dim"]))
        probe.net = probe._network(len(state["mean"]))
        probe.net.load_state_dict({k: torch.tensor(v) for k, v in state["layers"].items()})
        probe.net.eval()
    else:
        probe = LinearProbe()
    probe.state = state
    return probe


def _folds(rows, full, cfg):
    """Distribute empty questions too, keeping both inner splits trainable."""
    active = {r["question_id"] for r in rows}
    if not active <= full.keys() or len(active) < max(cfg.n_splits, 3) or cfg.n_splits < 2:
        raise ValueError("Not enough distinct candidate-bearing questions for grouped folds")
    if not 0 < cfg.inner_val_fraction < 1 or not 0 <= cfg.max_harmful_exit_rate <= 1:
        raise ValueError("Invalid inner calibration settings")
    rng = np.random.default_rng(cfg.seed)
    groups = [sorted(active), sorted(full.keys() - active)]
    for group in groups:
        rng.shuffle(group)
    for fold in range(cfg.n_splits):
        calibration, test = set(), set()
        for group_index, group in enumerate(groups):
            held_out = set(group[fold::cfg.n_splits])
            test.update(held_out)
            pool = [qid for qid in group if qid not in held_out]
            rng.shuffle(pool)
            size = round(len(pool) * cfg.inner_val_fraction)
            if group_index == 0:
                if len(pool) < 2:
                    raise ValueError("Need disjoint train and inner validation questions")
                size = min(len(pool) - 1, max(1, size))
            calibration.update(pool[:size])
        yield fold, full.keys() - test - calibration, calibration, test


def train_oof(rows, feature_type, cfg, full, save_dir=None):
    validate_rows(rows)
    x = np.asarray([make_features(r, feature_type, cfg.depth) for r in rows], dtype=np.float32)
    y = np.asarray([r["label"] for r in rows], dtype=np.int64)
    predictions = [None] * len(rows)
    details = []
    for fold, training, validation, test in _folds(rows, full, cfg):
        tr, va, te = [[i for i, row in enumerate(rows) if row["question_id"] in group]
                      for group in (training, validation, test)]
        probe = MLPProbe(cfg) if feature_type == "mlp" else LinearProbe(cfg)
        probe.fit(x[tr], y[tr], (x[va], y[va]))
        calibration = choose_threshold([rows[i] for i in va], probe.predict_proba(x[va]),
                                       {q: full[q] for q in validation}, cfg.max_harmful_exit_rate)
        details.append(dict(fold=fold, training=sorted(training), validation=sorted(validation),
                            held_out=sorted(test), best_epoch=probe.state.get("best_epoch"),
                            single_class_constant=probe.state.get("constant"), **calibration))
        if save_dir:
            write_json(Path(save_dir) / f"{feature_type}_fold{fold}_probe.json",
                       dict(feature=feature_type, fold=fold, threshold=calibration["threshold"],
                            depth=cfg.depth, development_ids=sorted(full), state=probe.state_dict()))
        for i, probability in zip(te, probe.predict_proba(x[te]), strict=True):
            row = rows[i]
            predictions[i] = dict(question_id=row["question_id"], candidate_id=row["candidate_id"],
                                  token_index=row["token_index"], cache_key=row["cache_key"],
                                  feature=feature_type, probability=probability, fold=fold,
                                  threshold=calibration["threshold"])
    if any(p is None or not 0 <= p["probability"] <= 1 for p in predictions):
        raise ValueError("Incomplete or invalid OOF predictions")
    auc = _auc(y, [p["probability"] for p in predictions])
    metrics = dict(feature_type=feature_type, n=len(rows), oof_complete=True, auc=auc,
                   auc_defined=auc is not None, fold_thresholds=details)
    return predictions, metrics
