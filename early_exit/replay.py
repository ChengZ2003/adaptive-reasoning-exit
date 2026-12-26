"""Replay forced-answer stopping and grading on existing rollout caches."""
from copy import deepcopy
from pathlib import Path

from .analysis import pilot_summary
from .answer import grade
from .io import read_jsonl, write_json, write_jsonl
from .rollout import _decode, answer_box_audit


def _replay_answer(row, item, tok):
    raw_ids = item.get("raw_generated_token_ids", item["generated_token_ids"])
    raw_reason = item.get("raw_termination_reason", item["termination_reason"])
    audit = answer_box_audit(tok, raw_ids, raw_reason)
    text = _decode(tok, audit["generated_token_ids"])
    suffix = row["forced_exit_suffix"].split("</think>")[-1]
    answer, status = grade(suffix + text, row["reference_answer"], row["dataset"], audit["truncated"])
    return {
        **item,
        **audit,
        "answer_text": text,
        "answer": answer,
        "status": status,
        "correct": status == "correct",
        "termination_reason": raw_reason,
    }


def _replay_native(row):
    """Regrade the native final segment without changing trajectory or cost."""
    answer, status = grade(
        row["final_segment"], row["reference_answer"], row["dataset"], row["truncated"]
    )
    row["full_answer"] = answer
    row["full_status"] = status
    row["full_correct"] = status == "correct"


def replay_rows(rows, tok):
    """Return a new list with answer-box stopping applied. Inputs are untouched."""
    replayed = []
    for original in rows:
        row = deepcopy(original)
        _replay_native(row)
        row["forced_answers"] = [
            {**_replay_answer(row, item, tok), "candidate_id": item["candidate_id"]}
            for item in row["forced_answers"]
        ]
        row["fixed_answers"] = [
            {**_replay_answer(row, item, tok), "budget": item["budget"]}
            for item in row["fixed_answers"]
        ]
        if row["full_short_applicable"]:
            raw_ids = row.get("full_short_raw_generated_token_ids")
            raw_reason = row.get("full_short_raw_termination_reason")
            item = {
                "generated_token_ids": (row["full_short_generated_token_ids"]
                                         if raw_ids is None else raw_ids),
                "termination_reason": (row["full_short_termination_reason"]
                                       if raw_reason is None else raw_reason),
            }
            short = _replay_answer(row, item, tok)
            for key in (
                "answer", "correct", "status", "generated_length", "generated_token_ids",
                "answer_text", "termination_reason", "truncated", "raw_generated_token_ids",
                "raw_generated_length", "raw_termination_reason", "answer_box_closed",
                "answer_box_token_count", "effective_termination_reason",
            ):
                row[f"full_short_{key}"] = short[key]
        replayed.append(row)
    return replayed


def replay_rollouts(input_paths, tokenizer_path, out_path, summary_path):
    inputs = [Path(path).resolve() for path in input_paths]
    output = Path(out_path).resolve()
    summary = Path(summary_path).resolve()
    if output in inputs or summary in inputs or output == summary:
        raise ValueError("Replay outputs must be distinct from inputs and from each other")
    rows = [row for path in inputs for row in read_jsonl(path)]
    if not rows:
        raise ValueError("Empty rollout cache")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    replayed = replay_rows(rows, tok)
    write_jsonl(output, replayed)
    write_json(summary, pilot_summary(replayed))
    return len(replayed)
