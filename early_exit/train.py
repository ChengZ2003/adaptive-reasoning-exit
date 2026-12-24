"""CLI-friendly probe training over candidate JSONL rows."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
from typing import Any, Optional, Union, List, Dict

from .config import ProbeConfig
from .io import read_jsonl, write_json, write_jsonl
from .probes import build_probe, make_features, train_oof


def train_final(rows: list[dict[str, Any]], feature_type: str, cfg: ProbeConfig) -> dict[str, Any]:
    probe = build_probe(feature_type, cfg)
    probe.fit([make_features(row, feature_type) for row in rows], [int(row["label"]) for row in rows])
    return probe.state_dict()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train grouped OOF lightweight probes")
    parser.add_argument("--input", required=True, help="candidate rows JSONL")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--feature", choices=["length", "entropy", "linear", "mlp"], action="append", dest="features")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--inner-val-fraction", type=float, default=0.2)
    parser.add_argument("--max-harmful-exit-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    args = parser.parse_args(argv)
    rows = list(read_jsonl(args.input))
    cfg = ProbeConfig(args.n_splits, args.inner_val_fraction, args.max_harmful_exit_rate, args.seed, args.epochs, args.learning_rate, args.hidden_dim)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "train_config.json", {"probe": cfg.__dict__, "features": args.features or ["length", "entropy", "linear", "mlp"], "n_rows": len(rows)})
    for feature in args.features or ["length", "entropy", "linear", "mlp"]:
        oof, metrics = train_oof(rows, feature, cfg)
        write_jsonl(out_dir / f"{feature}_oof.jsonl", oof)
        write_json(out_dir / f"{feature}_metrics.json", metrics)
        write_json(out_dir / f"{feature}_probe.json", train_final(rows, feature, cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
