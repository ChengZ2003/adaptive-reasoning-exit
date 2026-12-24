"""Apply a saved probe to candidate rows and emit per-question probabilities."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
from .io import read_jsonl
from .probes import predict_rows


def main(argv=None):
    parser=argparse.ArgumentParser(description="Predict candidate exit correctness")
    parser.add_argument("--input", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--feature", choices=["length", "entropy", "linear", "mlp"])
    parser.add_argument("--out", required=True)
    args=parser.parse_args(argv)
    rows=list(read_jsonl(args.input))
    state=json.loads(Path(args.probe).read_text(encoding="utf-8"))
    predictions=predict_rows(rows,state,args.feature)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0

if __name__ == "__main__": raise SystemExit(main())
