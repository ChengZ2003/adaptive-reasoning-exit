"""All costs count generated EOS. Injected input tokens are reported separately."""
from collections import Counter

DEFAULT_HIGH_CONFIDENCE = 0.90


def exit_cost(item):
    return item["token_index"] + item["generated_length"]


def saving(used, full):
    return 1 - used / full if full else None


def outcome_rates(full, exits):
    """full: qid -> full correctness. exits: qid -> forced correctness."""
    good = sum(full.values())
    bad = len(full) - good
    harmful = sum(full[q] and not label for q, label in exits.items())
    beneficial = sum(not full[q] and label for q, label in exits.items())
    return {
        "harmful_exit_count": harmful, "full_correct_count": good,
        "harmful_exit_rate": harmful / good if good else None,
        "beneficial_exit_count": beneficial, "full_incorrect_count": bad,
        "beneficial_exit_rate": beneficial / bad if bad else None,
    }


def failure_group(item, high_confidence_threshold):
    """Classify a harmful first exit. Baselines without a probe have no probability."""
    status = item["status"]
    if status not in ("incorrect", "parse_failed", "truncated"):
        raise ValueError(f"Unexpected harmful exit status: {status}")
    if (status == "incorrect" and high_confidence_threshold is not None
            and item["exit_probability"] >= high_confidence_threshold):
        return "high_confidence_wrong"
    return status


def failure_counts(harmful, high_confidence_threshold):
    if high_confidence_threshold is not None and not 0 <= high_confidence_threshold <= 1:
        raise ValueError("High-confidence threshold must be between 0 and 1")
    counts = Counter(failure_group(item, high_confidence_threshold) for item in harmful)
    high = counts["high_confidence_wrong"]
    return {
        "valid_wrong_answer_count": counts["incorrect"] + high,
        "high_confidence_threshold": high_confidence_threshold,
        "high_confidence_wrong_exit_count": high if high_confidence_threshold is not None else None,
        "parse_failure_count": counts["parse_failed"],
        "truncation_count": counts["truncated"],
    }


def full_result(row, short):
    """Return correctness, total generated cost and suffix cost for a non-exit."""
    if short and row["full_short_applicable"]:
        return (row["full_short_correct"],
                row["reasoning_token_count"] + row["full_short_generated_length"],
                row["suffix_token_count"])
    return row["full_correct"], row["generated_length"], 0


def _totals(rows, short, choices=None):
    thinking = generated = suffixes = correct = exits = 0
    for row in rows:
        item = choices[row["question_id"]] if choices is not None else None
        if item is None:
            label, cost, suffix = full_result(row, short)
            thinking += row["reasoning_token_count"]
        else:
            label, cost, suffix = item["correct"], exit_cost(item), item["suffix_token_count"]
            thinking += item["token_index"]
            exits += 1
        generated += cost
        suffixes += suffix
        correct += label
    return {
        "thinking_tokens": thinking, "final_answer_tokens": generated - thinking,
        "total_generated_tokens": generated, "injected_suffix_tokens": suffixes,
        "processed_tokens": generated + suffixes, "accuracy": correct / len(rows),
        "exit_count": exits, "exit_rate": exits / len(rows),
    }


def _compare(actual, baseline):
    return {
        **actual,
        "accuracy_delta": actual["accuracy"] - baseline["accuracy"],
        "thinking_token_reduction": saving(actual["thinking_tokens"], baseline["thinking_tokens"]),
        "token_reduction": saving(actual["total_generated_tokens"], baseline["total_generated_tokens"]),
        "processed_token_reduction": saving(actual["processed_tokens"], baseline["processed_tokens"]),
    }


def _token_saving_breakdown(rows, choices, *, actual_short, baseline_short):
    """Split a policy's baseline comparison by Native truncation status.

    ``choices`` is the actual first-exit decision map.  A ``None`` decision
    uses the requested Full-Native or Full-Short cost, while an exit always
    uses its forced-answer cost.  Keeping actual and baseline modes explicit
    prevents Full-Native/Full-Short cross-comparisons from silently using the
    wrong denominator.
    """
    groups = {
        "truncated": {"n": 0, "exit_count": 0, "baseline_tokens": 0,
                      "used_tokens": 0, "saved_tokens": 0},
        "not_truncated": {"n": 0, "exit_count": 0, "baseline_tokens": 0,
                          "used_tokens": 0, "saved_tokens": 0},
    }
    for row in rows:
        key = "truncated" if row["truncated"] else "not_truncated"
        group = groups[key]
        baseline = full_result(row, baseline_short)[1]
        item = choices.get(row["question_id"])
        used = exit_cost(item) if item is not None else full_result(row, actual_short)[1]
        group["n"] += 1
        group["exit_count"] += item is not None
        group["baseline_tokens"] += baseline
        group["used_tokens"] += used
        group["saved_tokens"] += baseline - used
    for group in groups.values():
        group["saving"] = saving(group["used_tokens"], group["baseline_tokens"])
    total_saved = sum(group["saved_tokens"] for group in groups.values())
    for group in groups.values():
        group["saved_token_share"] = (group["saved_tokens"] / total_saved
                                       if total_saved else None)
    return groups


def summarize_policy(rows, policy, choices, high_confidence_threshold=None, *, short_choices=None):
    """Keep the original Native replay at the top level, including harm diagnostics."""
    native = _totals(rows, short=False)
    short = _totals(rows, short=True)
    if policy in ("full_native", "full_short"):
        # A baseline always uses its own answer, including in a cross-comparison.
        on_native = on_short = native if policy == "full_native" else short
    else:
        on_native = _totals(rows, short=False, choices=choices)
        on_short = _totals(rows, short=True, choices=choices if short_choices is None else short_choices)
    vs_native = _compare(on_native, native)
    full = {row["question_id"]: row["full_correct"] for row in rows}
    exits = {qid: item["correct"] for qid, item in choices.items() if item is not None}
    harmful = [choices[qid] for qid, correct in exits.items() if full[qid] and not correct]
    n = len(rows)
    applicable = sum(row["full_short_applicable"] for row in rows)
    # Keep the policy-level accuracy definition conservative while exposing
    # the direction of each change from the original Native label.
    breakdown = {
        "original_correct_early_wrong_count": 0,
        "original_valid_wrong_early_correct_count": 0,
        "original_truncated_early_correct_count": 0,
        "original_parse_failed_early_correct_count": 0,
    }
    for row in rows:
        item = choices.get(row["question_id"])
        if item is not None:
            if row["full_correct"] and not item["correct"]:
                breakdown["original_correct_early_wrong_count"] += 1
            if row["full_status"] == "incorrect" and item["correct"]:
                breakdown["original_valid_wrong_early_correct_count"] += 1
            if row["full_status"] == "truncated" and item["correct"]:
                breakdown["original_truncated_early_correct_count"] += 1
            if row["full_status"] == "parse_failed" and item["correct"]:
                breakdown["original_parse_failed_early_correct_count"] += 1
    if policy == "full_native":
        native_decisions, native_actual_short = choices, False
        short_decisions, short_actual_short = choices, False
    elif policy == "full_short":
        native_decisions, native_actual_short = choices, True
        short_decisions, short_actual_short = choices, True
    else:
        native_decisions, native_actual_short = choices, False
        short_decisions = choices if short_choices is None else short_choices
        short_actual_short = True
    truncation_groups = _token_saving_breakdown(
        rows, native_decisions, actual_short=native_actual_short, baseline_short=False
    )
    short_truncation_groups = _token_saving_breakdown(
        rows, short_decisions, actual_short=short_actual_short, baseline_short=True
    )
    return {
        "policy": policy, "n": n, **vs_native,
        "vs_full_native": vs_native, "vs_full_short": _compare(on_short, short),
        "full_tokens": native["total_generated_tokens"], "generated_tokens": on_native["total_generated_tokens"],
        "full_short_applicable_count": applicable, "full_short_applicable_rate": applicable / n,
        "full_short_not_applicable_count": n - applicable, "full_short_not_applicable_rate": (n - applicable) / n,
        **outcome_rates(full, exits),
        **failure_counts(harmful, high_confidence_threshold),
        "outcome_breakdown": breakdown,
        **breakdown,
        "token_saving_by_truncation": {
            "vs_full_native": truncation_groups,
            "vs_full_short": short_truncation_groups,
        },
    }
