"""Stage commands for the adaptive early-exit pipeline."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from .analysis import compare_policies, failure_cases, pilot_summary, write_failure_html
from .config import ExperimentConfig
from .data import SOURCES, prepare_data
from .features import extract_features_jsonl, write_table
from .io import read_jsonl, unique_rows, write_json
from .metrics import DEFAULT_HIGH_CONFIDENCE
from .rollout import collect_jsonl
from .probes import FEATURES


def _config_from_args(args):
    if args.command == "init-config":
        cfg = ExperimentConfig.pilot(args.preset)
    else:
        cfg = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()
    changes = {k: v for k, v in vars(args).items() if v is not None and k in vars(cfg.generation)}
    cfg.generation = replace(cfg.generation, **changes)
    return cfg


def build_parser():
    parser = argparse.ArgumentParser(prog="early-exit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init-config")
    p.add_argument("--out", default="outputs/config.json")
    p.add_argument("--preset", choices=("gsm8k", "math500"), default="math500")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--forced-batch-size", type=int)
    p = sub.add_parser("prepare-data")
    p.add_argument("--dataset", choices=SOURCES, required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip", type=int, default=0,
                   help="Skip this many rows after the seeded permutation (reserved sets)")
    p.add_argument("--out", required=True)
    for cmd in ("collect", "extract-features"):
        p = sub.add_parser(cmd)
        p.add_argument("--input", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--config")
        p.add_argument("--model-id")
        p.add_argument("--revision")
        p.add_argument("--dtype", choices=("float16", "float32", "bfloat16"))
        p.add_argument("--device-map")
        p.add_argument("--limit", type=int)
        p.add_argument("--no-resume", action="store_true")
        if cmd == "collect":
            p.add_argument("--dry-run", action="store_true")
            for arg in ("max-new-tokens", "exit-max-new-tokens", "batch-size", "forced-batch-size", "seed"):
                p.add_argument("--" + arg, type=int)
            p.add_argument("--temperature", type=float)
            p.add_argument("--top-p", type=float)
    for cmd in ("pilot-summary", "candidate-table", "compare-policies", "failure-html"):
        p = sub.add_parser(cmd)
        p.add_argument("--rollouts", required=True, nargs="+" if cmd == "pilot-summary" else None)
        p.add_argument("--out", required=True)
        if cmd in ("compare-policies", "failure-html"):
            p.add_argument("--predictions", required=(cmd == "failure-html"),
                           nargs="+" if cmd == "compare-policies" else None, default=[])
            p.add_argument("--threshold", type=float, help="Override calibrated fold thresholds")
            p.add_argument("--high-confidence-threshold", type=float, default=DEFAULT_HIGH_CONFIDENCE,
                           help="Classify wrong exits after replay (default 0.90)")
            if cmd == "compare-policies":
                p.add_argument("--natural-budgets", type=int, nargs="*", default=[])
                p.add_argument("--probe-budgets", type=int, nargs="*", default=[])
    p = sub.add_parser("train-independent", help="Fit one frozen probe on a development split")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--feature", choices=FEATURES, required=True)
    p.add_argument("--config")
    p.add_argument("--depth", choices=("0.25", "0.50", "0.75", "1.00", "all"))
    p.add_argument("--formal-independent", action="store_true",
                   help="Use the frozen independent-test settings")
    p = sub.add_parser("predict", help="Apply a frozen probe to disjoint candidate features")
    p.add_argument("--input", required=True)
    p.add_argument("--probe", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("replay-forced")
    p.add_argument("--rollouts", required=True, nargs="+")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--summary", required=True)
    return parser


def _rows(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return list(read_jsonl(path))


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "init-config":
        _config_from_args(args).save(args.out)
    elif args.command == "prepare-data":
        prepare_data(args.dataset, args.size, args.seed, args.out, args.skip)
    elif args.command in ("collect", "extract-features"):
        cfg = _config_from_args(args)
        if getattr(args, "dry_run", False):
            questions = unique_rows(_rows(args.input))
            if not questions or any(not q.get("question") or "answer" not in q for q in questions.values()):
                raise ValueError("Expected question_id, question, answer")
            print(json.dumps(dict(input_rows=len(questions), config=cfg.to_dict())))
            return 0
        fn = collect_jsonl if args.command == "collect" else extract_features_jsonl
        n = fn(args.input, args.out, cfg, args.limit, not args.no_resume)
        print(json.dumps({"written": n, "out": args.out}))
    elif args.command == "pilot-summary":
        rows = [row for path in args.rollouts for row in _rows(path)]
        write_json(args.out, pilot_summary(rows))
    elif args.command == "candidate-table":
        write_table(_rows(args.rollouts), args.rollouts, args.out)
    elif args.command == "compare-policies":
        records = {}
        for path in args.predictions:
            predictions = _rows(path)
            if not predictions or predictions[0]["feature"] in records:
                raise ValueError("Expected a nonempty OOF JSONL per distinct probe")
            records[predictions[0]["feature"]] = predictions
        stats = compare_policies(_rows(args.rollouts), records, args.threshold, args.high_confidence_threshold,
                                 args.natural_budgets, args.probe_budgets)
        write_json(args.out, stats)
    elif args.command == "failure-html":
        cases = failure_cases(_rows(args.rollouts), _rows(args.predictions), args.threshold)
        write_failure_html(cases, args.out, args.high_confidence_threshold)
    elif args.command == "replay-forced":
        from .replay import replay_rollouts

        replay_rollouts(args.rollouts, args.tokenizer, args.out, args.summary)
    elif args.command == "train-independent":
        from dataclasses import replace
        from .config import ProbeConfig
        from .independent import train_independent_table
        if args.formal_independent and args.config:
            raise ValueError("Choose --formal-independent or --config, not both")
        cfg = (ProbeConfig.formal_independent() if args.formal_independent
               else ExperimentConfig.load(args.config).probe if args.config else ProbeConfig())
        if args.depth is not None:
            cfg = replace(cfg, depth=args.depth)
        train_independent_table(args.input, args.out, args.feature, cfg)
    elif args.command == "predict":
        from .predict import main as predict_main
        predict_main(["--input", args.input, "--probe", args.probe, "--out", args.out])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
