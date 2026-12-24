"""Probe definitions and question-grouped OOF training.

The module has a NumPy/sklearn-free fallback for fixture tests and serialises a
portable linear/MLP state.  Real Colab runs use torch when available.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math
import random
from typing import Any, Callable, Iterable, Sequence, Optional, Union, List, Dict

from .io import write_json

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised on the local minimal environment
    np = None


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _dot(w: Sequence[float], x: Sequence[float]) -> float:
    return sum(float(a) * float(b) for a, b in zip(w, x))


def _mean(xs: Sequence[Sequence[float]]) -> list[float]:
    if not xs:
        return []
    return [sum(row[j] for row in xs) / len(xs) for j in range(len(xs[0]))]


@dataclass
class Standardizer:
    mean: list[float]
    scale: list[float]

    @classmethod
    def fit(cls, x: list[list[float]]) -> "Standardizer":
        if not x:
            return cls([], [])
        mean = _mean(x)
        scale = []
        for j, m in enumerate(mean):
            variance = sum((row[j] - m) ** 2 for row in x) / max(1, len(x))
            scale.append(math.sqrt(variance) or 1.0)
        return cls(mean, scale)

    def transform(self, x: list[list[float]]) -> list[list[float]]:
        return [[(v - m) / s for v, m, s in zip(row, self.mean, self.scale)] for row in x]


class BaseProbe:
    name = "base"

    def fit(self, x: list[list[float]], y: list[int]) -> "BaseProbe":
        raise NotImplementedError

    def predict_proba(self, x: list[list[float]]) -> list[float]:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        return {"name": self.name}

    def save(self, path: Union[str, Path]) -> None:
        write_json(path, self.state_dict())


class LengthProbe(BaseProbe):
    name = "length"

    def __init__(self) -> None:
        self.scale = 1.0
        self.center = 0.0
        self.weight = 1.0
        self.bias = 0.0

    def fit(self, x: list[list[float]], y: list[int]) -> "LengthProbe":
        values = [float(row[0]) for row in x]
        self.center = sum(values) / len(values) if values else 0.0
        self.scale = math.sqrt(sum((v - self.center) ** 2 for v in values) / max(1, len(values))) or 1.0
        z = [(v - self.center) / self.scale for v in values]
        weights, self.bias = _fit_logistic_gd([[v] for v in z], y)
        self.weight = weights[0] if weights else 0.0
        return self

    def predict_proba(self, x: list[list[float]]) -> list[float]:
        return [_sigmoid(self.bias + self.weight * ((float(row[0]) - self.center) / self.scale)) for row in x]

    def state_dict(self) -> dict[str, Any]:
        return {"name": self.name, "center": self.center, "scale": self.scale, "weight": self.weight, "bias": self.bias}


class EntropyProbe(BaseProbe):
    name = "entropy"

    def __init__(self) -> None:
        self.inner = LengthProbe()

    def fit(self, x: list[list[float]], y: list[int]) -> "EntropyProbe":
        self.inner.fit(x, y)
        return self

    def predict_proba(self, x: list[list[float]]) -> list[float]:
        return self.inner.predict_proba(x)

    def state_dict(self) -> dict[str, Any]:
        state = self.inner.state_dict()
        state["name"] = self.name
        return state


class LinearProbe(BaseProbe):
    name = "linear"

    def __init__(self) -> None:
        self.standardizer = Standardizer([], [])
        self.weights: list[float] = []
        self.bias = 0.0

    def fit(self, x: list[list[float]], y: list[int]) -> "LinearProbe":
        self.standardizer = Standardizer.fit(x)
        z = self.standardizer.transform(x)
        self.weights, self.bias = _fit_logistic_gd(z, y)
        return self

    def predict_proba(self, x: list[list[float]]) -> list[float]:
        z = self.standardizer.transform(x)
        return [_sigmoid(self.bias + _dot(self.weights, row)) for row in z]

    def state_dict(self) -> dict[str, Any]:
        return {"name": self.name, "mean": self.standardizer.mean, "scale": self.standardizer.scale, "weights": self.weights, "bias": self.bias}


class MLPProbe(LinearProbe):
    """Small one-hidden-layer MLP. Uses torch when present, GD fallback otherwise."""
    name = "mlp"

    def __init__(self, hidden_dim: int = 64, epochs: int = 100, learning_rate: float = 1e-3, seed: int = 42) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.seed = seed
        self.hidden_weights: list[list[float]] = []
        self.hidden_bias: list[float] = []
        self.out_weights: list[float] = []
        self.out_bias = 0.0
        self._use_torch = False

    def fit(self, x: list[list[float]], y: list[int]) -> "MLPProbe":
        # Keep the implementation portable. The deterministic NumPy-free branch is
        # enough for local smoke tests, while the model is still a true MLP on torch.
        self.standardizer = Standardizer.fit(x)
        z = self.standardizer.transform(x)
        if not z:
            return self
        try:
            import torch
            torch.manual_seed(self.seed)
            tx = torch.tensor(z, dtype=torch.float32)
            ty = torch.tensor(y, dtype=torch.float32).view(-1, 1)
            hidden = max(2, min(self.hidden_dim, 128))
            net = torch.nn.Sequential(torch.nn.Linear(len(z[0]), hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1))
            opt = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
            for _ in range(self.epochs):
                opt.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(tx), ty)
                loss.backward()
                opt.step()
            self.hidden_weights = net[0].weight.detach().tolist()
            self.hidden_bias = net[0].bias.detach().tolist()
            self.out_weights = net[2].weight.detach().tolist()[0]
            self.out_bias = float(net[2].bias.detach().item())
            self._use_torch = True
        except ImportError:
            # A linear fallback still yields a valid, named MLP baseline on minimal
            # machines. Colab installs torch and takes the branch above.
            self.weights, self.bias = _fit_logistic_gd(z, y)
        return self

    def predict_proba(self, x: list[list[float]]) -> list[float]:
        z = self.standardizer.transform(x)
        if self._use_torch:
            return [_sigmoid(self.out_bias + sum(ow * math.tanh(self.hidden_bias[h] + _dot(self.hidden_weights[h], row)) for h, ow in enumerate(self.out_weights))) for row in z]
        return [_sigmoid(self.bias + _dot(self.weights, row)) for row in z]

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "mean": self.standardizer.mean, "scale": self.standardizer.scale,
            "hidden_weights": self.hidden_weights, "hidden_bias": self.hidden_bias,
            "out_weights": self.out_weights, "out_bias": self.out_bias,
            "weights": self.weights, "bias": self.bias, "use_torch": self._use_torch,
        }


def _fit_logistic_gd(x: list[list[float]], y: list[int], epochs: int = 300, lr: float = 0.05) -> tuple[list[float], float]:
    if not x:
        return [], 0.0
    d = len(x[0])
    w = [0.0] * d
    b = 0.0
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for row, target in zip(x, y):
            error = _sigmoid(b + _dot(w, row)) - float(target)
            gb += error
            for j, value in enumerate(row):
                gw[j] += error * value
        n = max(1, len(x))
        b -= lr * gb / n
        w = [weight - lr * grad / n for weight, grad in zip(w, gw)]
    return w, b


def make_features(row: dict[str, Any], feature_type: str) -> list[float]:
    if feature_type == "length":
        return [float(row.get("generated_length", len(row.get("reasoning", "").split())))]
    if feature_type == "entropy":
        ent = row.get("entropy", 0.0)
        if isinstance(ent, (list, tuple)):
            ent = ent[-1] if ent else 0.0
        return [float(ent or 0.0)]
    hidden = row.get("hidden_states", {})
    result: list[float] = []
    for key in sorted(hidden, key=float):
        value = hidden[key]
        if isinstance(value, dict):
            # A defensive path for caches that group vectors by candidate position.
            value = value.get("vector", value.get("values", []))
        result.extend(float(v) for v in value)
    if feature_type == "linear":
        return result
    if feature_type == "mlp":
        return result
    raise ValueError(f"Unknown feature type: {feature_type}")


def build_probe(feature_type: str, probe_config: Any) -> BaseProbe:
    if feature_type == "length":
        return LengthProbe()
    if feature_type == "entropy":
        return EntropyProbe()
    if feature_type == "linear":
        return LinearProbe()
    if feature_type == "mlp":
        return MLPProbe(probe_config.hidden_dim, probe_config.epochs, probe_config.learning_rate, probe_config.seed)
    raise ValueError(f"Unknown feature type: {feature_type}")


def _split_inner_indices(indices: list[int], rows: list[dict[str, Any]], fraction: float, seed: int) -> tuple[list[int], list[int]]:
    groups: dict[str, list[int]] = {}
    for idx in indices:
        groups.setdefault(str(rows[idx]["question_id"]), []).append(idx)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    n_val = max(1, int(round(len(keys) * fraction))) if len(keys) > 1 else 0
    val_keys = set(keys[:n_val])
    val = [idx for key in keys if key in val_keys for idx in groups[key]]
    train = [idx for idx in indices if idx not in set(val)]
    if not train and val:
        train, val = val[:-1], val[-1:]
    return train, val


def _question_strata(rows: list[dict[str, Any]], n_splits: int, seed: int) -> list[list[int]]:
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(str(row["question_id"]), []).append(i)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    # A one-question-per-fold OOF split is useful for small fixtures. For larger
    # datasets this naturally becomes the requested K-fold partition.
    fold_count = max(2, min(n_splits, len(keys))) if len(keys) >= 2 else 1
    folds = [[] for _ in range(fold_count)]
    for i, key in enumerate(keys):
        folds[i % len(folds)].extend(groups[key])
    return folds


def _auc(y: list[int], p: list[float]) -> float:
    pairs = sorted(zip(p, y))
    pos = sum(y)
    neg = len(y) - pos
    if not pos or not neg:
        return 0.5
    rank_sum = sum(i + 1 for i, (_, label) in enumerate(pairs) if label)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def train_oof(
    rows: list[dict[str, Any]],
    feature_type: str,
    probe_config: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit one probe per question-grouped fold and emit OOF probabilities."""
    folds = _question_strata(rows, probe_config.n_splits, probe_config.seed)
    oof = [{"question_id": str(row["question_id"]), "candidate_id": int(row.get("candidate_id", 0)), "probability": None, "fold": None, "threshold": None} for row in rows]
    all_y: list[int] = []
    all_p: list[float] = []
    fold_thresholds: list[dict[str, Any]] = []
    for fold_id, val_indices in enumerate(folds):
        val_set = set(val_indices)
        outer_train_indices = [i for i in range(len(rows)) if i not in val_set]
        inner_train_indices, inner_val_indices = _split_inner_indices(
            outer_train_indices, rows, float(getattr(probe_config, "inner_val_fraction", 0.2)),
            int(getattr(probe_config, "seed", 42)) + fold_id,
        )
        # Thresholds are selected exclusively from an inner split of the outer
        # training questions. The OOF fold stays untouched until final prediction.
        threshold_probe = build_probe(feature_type, probe_config)
        threshold_probe.fit(
            [make_features(rows[i], feature_type) for i in inner_train_indices],
            [int(rows[i]["label"]) for i in inner_train_indices],
        )
        inner_p = threshold_probe.predict_proba([make_features(rows[i], feature_type) for i in inner_val_indices]) if inner_val_indices else []
        inner_y = [int(rows[i]["label"]) for i in inner_val_indices]
        inner_full = [int(rows[i].get("full_correct", 0)) for i in inner_val_indices]
        from .analysis import choose_threshold
        threshold = choose_threshold(
            inner_p, inner_y, inner_full,
            float(getattr(probe_config, "max_harmful_exit_rate", 0.05)),
            question_ids=[str(rows[i]["question_id"]) for i in inner_val_indices],
            candidate_ids=[int(rows[i].get("candidate_id", 0)) for i in inner_val_indices],
        ) if inner_p else {"threshold": 1.0, "coverage": 0.0, "accuracy": 0.0, "harmful_exit_rate": 0.0}
        threshold["fold"] = fold_id
        fold_thresholds.append(threshold)

        probe = build_probe(feature_type, probe_config)
        probe.fit(
            [make_features(rows[i], feature_type) for i in outer_train_indices],
            [int(rows[i]["label"]) for i in outer_train_indices],
        )
        p = probe.predict_proba([make_features(rows[i], feature_type) for i in val_indices])
        for idx, prob in zip(val_indices, p):
            oof[idx].update(probability=float(prob), fold=fold_id, threshold=float(threshold["threshold"]))
        all_y.extend(int(rows[i]["label"]) for i in val_indices)
        all_p.extend(p)
    metrics = {"feature_type": feature_type, "n": len(rows), "auc": _auc(all_y, all_p), "oof_complete": all(x["probability"] is not None for x in oof), "fold_thresholds": fold_thresholds}
    return oof, metrics


def load_probe(state: dict[str, Any]) -> BaseProbe:
    """Reconstruct a probe saved by ``train.py`` without pickle or code execution."""
    name = state.get("name")
    if name == "length":
        probe = LengthProbe()
        probe.center = float(state.get("center", 0.0)); probe.scale = float(state.get("scale", 1.0))
        probe.weight = float(state.get("weight", 0.0)); probe.bias = float(state.get("bias", 0.0))
        return probe
    if name == "entropy":
        probe = EntropyProbe()
        probe.inner = load_probe({**state, "name": "length"})
        return probe
    if name == "linear":
        probe = LinearProbe()
        probe.standardizer = Standardizer(list(state.get("mean", [])), list(state.get("scale", [])))
        probe.weights = list(map(float, state.get("weights", []))); probe.bias = float(state.get("bias", 0.0))
        return probe
    if name == "mlp":
        probe = MLPProbe()
        probe.standardizer = Standardizer(list(state.get("mean", [])), list(state.get("scale", [])))
        probe.hidden_weights = [[float(v) for v in row] for row in state.get("hidden_weights", [])]
        probe.hidden_bias = [float(v) for v in state.get("hidden_bias", [])]
        probe.out_weights = [float(v) for v in state.get("out_weights", [])]
        probe.out_bias = float(state.get("out_bias", 0.0))
        probe.weights = [float(v) for v in state.get("weights", [])]; probe.bias = float(state.get("bias", 0.0))
        probe._use_torch = bool(state.get("use_torch", False)) and bool(probe.hidden_weights)
        return probe
    raise ValueError(f"Unknown saved probe name: {name}")


def predict_rows(rows: list[dict[str, Any]], state: dict[str, Any], feature_type: Optional[str] = None) -> dict[str, list[float]]:
    probe = load_probe(state)
    feature_type = feature_type or state.get("name")
    grouped: dict[str, list[float]] = {}
    for row in rows:
        qid = str(row["question_id"])
        grouped.setdefault(qid, []).append(float(probe.predict_proba([make_features(row, feature_type)])[0]))
    return grouped
