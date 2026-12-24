"""All costs count generated EOS. Injected input tokens are reported separately."""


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


def summarize_policy(rows, policy, choices):
    full = {row["question_id"]: row["full_correct"] for row in rows}
    exits = {qid: item["correct"] for qid, item in choices.items() if item is not None}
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
    }
