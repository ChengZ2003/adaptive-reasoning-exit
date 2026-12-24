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


def summarize_policy(rows, policy, choices, high_confidence_threshold=None):
    full = {row["question_id"]: row["full_correct"] for row in rows}
    exits = {qid: item["correct"] for qid, item in choices.items() if item is not None}
    harmful = [choices[qid] for qid, correct in exits.items() if full[qid] and not correct]
    n = len(rows)
    total = sum(row["generated_length"] for row in rows)
    used = suffixes = 0
    for row in rows:
        item = choices[row["question_id"]]
        used += exit_cost(item) if item else row["generated_length"]
        suffixes += item["suffix_token_count"] if item else 0
    return {
        "policy": policy, "n": n, "exit_count": len(exits), "exit_rate": len(exits) / n,
        "accuracy": sum(exits.get(qid, result) for qid, result in full.items()) / n,
        "full_tokens": total, "generated_tokens": used, "injected_suffix_tokens": suffixes,
        "processed_tokens": used + suffixes, "token_reduction": saving(used, total),
        "processed_token_reduction": saving(used + suffixes, total),
        **outcome_rates(full, exits),
        **failure_counts(harmful, high_confidence_threshold),
    }
