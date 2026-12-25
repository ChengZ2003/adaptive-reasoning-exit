"""Batched causal forwards, with per-question float16 tensors on disk."""
from collections import defaultdict
import math
import os
from pathlib import Path

import torch

from .config import DEPTHS
from .io import (append_jsonl, checked_model_dtype, config_hash, pending_rows, read_json, read_jsonl,
                 unique_rows, write_json, write_jsonl)
from .modeling import extract_batch_features, load_causal_lm


def _indexed(items):
    return unique_rows(items, "candidate_id")


def checked_candidates(row):
    points = _indexed(row["candidates"])
    labels = _indexed(row["forced_answers"])
    times = [p["token_index"] for p in points.values()]
    if (points.keys() != labels.keys() or len(set(times)) != len(times)
            or any(type(x.get("correct")) is not bool for x in labels.values())
            or any(not 0 < t <= row["reasoning_token_count"] for t in times)
            or any(labels[c]["token_index"] != p["token_index"] for c, p in points.items())):
        raise ValueError(f"Candidate/label misalignment for {row['question_id']}")
    return sorted(labels.values(), key=lambda x: x["token_index"])


def _feature_input(row):
    prompt, generated = row["prompt_token_ids"], row["generated_token_ids"]
    if not prompt or len(prompt) != row["prompt_token_count"] or len(generated) != row["generated_length"]:
        raise ValueError("Invalid original token IDs")
    labels = checked_candidates(row)
    positions = [len(prompt) + item["token_index"] - 1 for item in labels]
    return prompt + generated, positions, [item["candidate_id"] for item in labels]


def _save_features(result, path, positions, ids, vectors, entropy):
    if not torch.isfinite(vectors).all() or not all(map(math.isfinite, entropy)):
        raise ValueError("Nonfinite extracted features")
    result["candidate_features"] = [
        dict(candidate_id=cid, absolute_position=pos, entropy=h)
        for cid, pos, h in zip(ids, positions, entropy, strict=True)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(question_id=result["question_id"], cache_key=result["cache_key"], candidate_ids=ids,
                   positions=positions, depths=list(DEPTHS), hidden_states=vectors)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    result["hidden_state_cache_file"] = str(path.relative_to(path.parent.parent))


def extract_features_jsonl(input_path, out_path, cfg, limit=None, resume=True):
    source = unique_rows(read_jsonl(input_path))
    out = Path(out_path)
    if not source or Path(input_path).resolve() == out.resolve():
        raise ValueError("Provide nonempty rollouts and a distinct feature output")
    if any(r.get("rollout_key") != cfg.rollout_key() for r in source.values()):
        raise ValueError("Rollout configuration mismatch. Use its saved config.")
    dtype = checked_model_dtype(source.values())
    keys = {qid: config_hash(["features-v2", row, DEPTHS]) for qid, row in source.items()}
    pending, cached = pending_rows(source, out, keys, resume)
    for row in cached.values():
        if row.get("model_dtype") != dtype:
            raise ValueError(f"Cached feature model_dtype differs from generation for {row['question_id']}")
        if row["candidates"] and not (out.parent / row["hidden_state_cache_file"]).is_file():
            raise ValueError("Missing cached tensor. Regenerate features with --no-resume.")
    pending = pending[:limit]
    if not pending:
        return 0
    _, model = load_causal_lm(cfg.generation)
    if dtype != str(model.dtype):
        raise ValueError(f"Feature model dtype {model.dtype} differs from generation {dtype}")
    if not resume:
        write_jsonl(out, [])
    folder = out.parent / (out.stem + "_hidden_states")
    size = cfg.generation.batch_size
    for start in range(0, len(pending), size):
        batch = pending[start:start + size]
        inputs = [_feature_input(row) for row in batch]
        outputs = iter(extract_batch_features(model, [(seq, pos) for seq, pos, _ in inputs if pos]))
        for row, (_, positions, ids) in zip(batch, inputs, strict=True):
            key = keys[row["question_id"]]
            result = dict(row, cache_key=key, candidate_features=[])
            if positions:
                _save_features(result, folder / f"{key}.pt", positions, ids, *next(outputs))
            append_jsonl(out, result)
    return len(pending)


def candidate_rows(rollouts):
    """Keep references, labels and alignment metadata, no trace or vector copies."""
    rows = []
    for row in rollouts:
        if "candidate_features" not in row:
            raise ValueError("Run extract-features before candidate-table")
        labels = checked_candidates(row)
        features = _indexed(row["candidate_features"])
        if features.keys() != _indexed(labels).keys():
            raise ValueError("Feature/label ID mismatch")
        for item in labels:
            cid, t = item["candidate_id"], item["token_index"]
            feature = features[str(cid)]
            pos = len(row["prompt_token_ids"]) + t - 1
            if pos != feature["absolute_position"]:
                raise ValueError("Feature/label position mismatch")
            rows.append(dict(question_id=row["question_id"], candidate_id=cid, token_index=t,
                             label=int(item["correct"]), entropy=feature["entropy"],
                             absolute_position=pos, cache_key=row["cache_key"],
                             tensor_file=row["hidden_state_cache_file"]))
    return rows


def write_table(rollouts, source_path, table_path):
    questions = unique_rows(rollouts)
    if not questions or Path(source_path).resolve() == Path(table_path).resolve():
        raise ValueError("Provide nonempty features and a distinct candidate table path")
    rows = candidate_rows(questions.values())
    # Resolve directory aliases (e.g. macOS /var -> /private/var) before counting "..".
    source_dir = Path(source_path).parent.resolve()
    table_dir = Path(table_path).parent.resolve()
    for row in rows:
        row["tensor_file"] = os.path.relpath(source_dir / row["tensor_file"], table_dir)
    # Also retain questions with zero candidates for inner calibration denominators.
    meta = {qid: dict(full_correct=r["full_correct"], cache_key=r["cache_key"],
                      count=len(r["candidates"])) for qid, r in questions.items()}
    write_jsonl(table_path, rows)
    write_json(str(table_path) + ".questions.json",
               {"questions": meta, "table_hash": table_hash(rows), "questions_hash": config_hash(meta)})


def table_hash(rows):
    return config_hash(sorted(rows, key=lambda r: (r["question_id"], r["candidate_id"])))


def load_table(table_path):
    rows = list(read_jsonl(table_path))
    meta = read_json(str(table_path) + ".questions.json")
    if not rows or not meta or meta["table_hash"] != table_hash(rows):
        raise ValueError("Empty or changed candidate table. Rebuild from extract-features output.")
    questions = meta["questions"]
    if meta["questions_hash"] != config_hash(questions):
        raise ValueError("Changed question manifest")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["question_id"]].append(row)
    if set(grouped) - questions.keys():
        raise ValueError("Unexpected question in table")
    width = None
    for qid, info in questions.items():
        group = grouped[qid]
        if len(group) != info["count"]:
            raise ValueError(f"Missing label for {qid}")
        if not group:
            continue
        by_id = _indexed(group)
        file = Path(table_path).parent / group[0]["tensor_file"]
        data = torch.load(file, map_location="cpu", weights_only=True)
        ids = data["candidate_ids"]
        x = data["hidden_states"]
        if (data["question_id"] != qid or data["cache_key"] != info["cache_key"]
                or data["depths"] != list(DEPTHS) or len(ids) != len(group)
                or set(map(str, ids)) != by_id.keys() or len(data["positions"]) != len(ids)):
            raise ValueError(f"Tensor/label mismatch for {qid}")
        if (x.ndim != 3 or x.shape[:2] != (len(ids), len(DEPTHS)) or x.shape[2] == 0
                or x.dtype != torch.float16 or not torch.isfinite(x).all()
                or width is not None and width != x.shape[2]):
            raise ValueError(f"Invalid hidden states for {qid}")
        width = x.shape[2]
        for i, cid in enumerate(ids):
            row = by_id[str(cid)]
            if (row["tensor_file"] != group[0]["tensor_file"] or row["cache_key"] != data["cache_key"]
                    or row["absolute_position"] != data["positions"][i]):
                raise ValueError(f"Misaligned candidate for {qid}")
            row["hidden_states"] = x[i].numpy()
    rows.sort(key=lambda r: (r["question_id"], r["token_index"]))
    return rows, {qid: info["full_correct"] for qid, info in questions.items()}
