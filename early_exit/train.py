"""Fit and evaluate frozen inner models on disjoint outer question folds."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path

from .config import DEPTHS, ExperimentConfig
from .features import load_table
from .io import config_hash, read_json, write_json, write_jsonl
from .probes import FEATURES, train_oof, validate_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--config")
    parser.add_argument("--feature", choices=FEATURES, action="append")
    parser.add_argument("--save-folds", action="store_true")
    parser.add_argument("--depth", choices=(*DEPTHS, "all"))
    for key in ("n-splits", "seed", "epochs", "hidden-dim", "patience", "batch-size"):
        parser.add_argument("--" + key, type=int)
    for key in ("inner-val-fraction", "max-harmful-exit-rate", "learning-rate", "weight-decay", "c"):
        parser.add_argument("--" + key, type=float)
    args = parser.parse_args(argv)
    base = (ExperimentConfig.load(args.config) if args.config else ExperimentConfig()).probe
    cfg = replace(base, **{k: v for k, v in vars(args).items() if v is not None and k in asdict(base)})
    if min(cfg.batch_size, cfg.hidden_dim, cfg.epochs, cfg.patience, cfg.c, cfg.learning_rate) <= 0:
        parser.error("Training sizes, rates and patience must be positive")
    rows, full = load_table(args.input)
    validate_rows(rows)
    features = args.feature or FEATURES
    meta = read_json(args.input + ".questions.json")
    write_json(args.out_dir / "train_config.json", dict(probe=asdict(cfg), features=features,
               table_hash=meta["table_hash"], questions_hash=config_hash(meta["questions"]),
               protocol="grouped inner fit + validation early stopping and calibration, no refit"))
    for feature in features:
        predictions, metrics = train_oof(rows, feature, cfg, full, args.out_dir if args.save_folds else None)
        write_jsonl(args.out_dir / f"{feature}_oof.jsonl", predictions)
        write_json(args.out_dir / f"{feature}_metrics.json", metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
