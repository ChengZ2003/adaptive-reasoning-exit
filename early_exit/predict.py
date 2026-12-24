"""Optional inference on a disjoint dataset with a saved, calibrated fold model."""
import argparse

from .features import load_table
from .io import read_json, write_jsonl
from .probes import load_probe, make_features, validate_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    rows, full = load_table(args.input)
    validate_rows(rows)
    saved = read_json(args.probe)
    if set(saved["development_ids"]).intersection(full):
        raise ValueError("Use OOF predictions for development questions")
    probe = load_probe(saved["state"])
    x = [make_features(r, saved["feature"], saved["depth"]) for r in rows]
    records = []
    for row, prob in zip(rows, probe.predict_proba(x), strict=True):
        records.append(dict(question_id=row["question_id"], candidate_id=row["candidate_id"],
                            token_index=row["token_index"], cache_key=row["cache_key"],
                            probability=prob, feature=saved["feature"], fold=saved["fold"],
                            threshold=saved["threshold"], source="independent"))
    write_jsonl(args.out, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
