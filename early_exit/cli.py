"""Command line entry point for all experiment stages."""
from __future__ import annotations
from typing import Optional, Union, List, Dict

import argparse
from pathlib import Path
import json
import sys

from .analysis import candidate_rows, choose_threshold, failure_cases, pilot_summary, write_failure_html
from .config import ExperimentConfig
from .io import read_jsonl, write_json, write_jsonl
from .rollout import collect_jsonl


def _config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    cfg = ExperimentConfig()
    if args.config:
        cfg = ExperimentConfig.load(args.config)
    if getattr(args, "model_id", None): cfg.generation.model_id = args.model_id
    if getattr(args, "max_new_tokens", None): cfg.generation.max_new_tokens = args.max_new_tokens
    if getattr(args, "temperature", None) is not None: cfg.generation.temperature = args.temperature
    if getattr(args, "top_p", None) is not None: cfg.generation.top_p = args.top_p
    return cfg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="early-exit", description="Hidden-state adaptive early-exit experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init-config", help="write a reproducible default config")
    p.add_argument("--out", default="outputs/config.json")
    p = sub.add_parser("collect", help="generate full rollouts and forced exits")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config")
    p.add_argument("--model-id")
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--temperature", type=float)
    p.add_argument("--top-p", type=float)
    p.add_argument("--limit", type=int)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--dry-run", action="store_true", help="validate input/config without loading a model")
    p = sub.add_parser("extract-features", help="single-forward hidden states from cached token IDs")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config")
    p.add_argument("--model-id")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--device-map", default="auto")
    p.add_argument("--limit", type=int)
    p.add_argument("--no-resume", action="store_true")
    p = sub.add_parser("pilot-summary", help="summarise cached pilot rollouts")
    p.add_argument("--rollouts", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("candidate-table", help="flatten candidate labels for probe training")
    p.add_argument("--rollouts", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare-policies", help="summarise full/fixed/probe policies")
    p.add_argument("--rollouts", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--fixed-fraction", type=float, default=0.5)
    p.add_argument("--out", required=True)
    p = sub.add_parser("failure-html", help="render cached failure cases")
    p.add_argument("--rollouts", required=True)
    p.add_argument("--predictions", required=True, help="JSON mapping question_id to probability list")
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--out", required=True)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "init-config":
        ExperimentConfig().save(args.out)
        return 0
    if args.command == "extract-features":
        from .features import extract_features_jsonl
        cfg = _config_from_args(args)
        model_id = args.model_id or cfg.generation.model_id
        try:
            n = extract_features_jsonl(args.input, args.out, model_id, args.dtype, args.device_map, args.limit, not args.no_resume)
        except Exception as exc:
            print(f"extract-features failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"written": n, "out": args.out}, ensure_ascii=False))
        return 0
    if args.command == "collect":
        cfg = _config_from_args(args)
        if args.batch_size:
            cfg.generation.batch_size = args.batch_size
        if args.dry_run:
            pending = list(read_jsonl(args.input))
            print(json.dumps({"dry_run": True, "input_rows": len(pending), "model_id": cfg.generation.model_id, "batch_size": cfg.generation.batch_size}, ensure_ascii=False))
            return 0
        cfg.save(Path(args.out).with_name("config.json"))
        try:
            n = collect_jsonl(args.input, args.out, cfg, args.limit, not args.no_resume, batch_size=cfg.generation.batch_size)
        except Exception as exc:
            print(f"collect failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"written": n, "out": args.out}, ensure_ascii=False))
        return 0
    rollouts = list(read_jsonl(args.rollouts))
    if args.command == "pilot-summary":
        write_json(args.out, pilot_summary(rollouts))
    elif args.command == "candidate-table":
        write_jsonl(args.out, candidate_rows(rollouts))
    elif args.command == "compare-policies":
        from .analysis import compare_policies
        try:
            predictions = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
            write_json(args.out, compare_policies(rollouts, predictions, args.threshold, args.fixed_fraction))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"compare-policies failed: {exc}", file=sys.stderr)
            return 2
    elif args.command == "failure-html":
        try:
            predictions = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
            write_failure_html(failure_cases(rollouts, predictions, args.threshold), args.out)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"failure-html failed: {exc}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
