"""Oracle, exact budgets and strict OOF replay in observed token order."""
from collections import Counter, defaultdict
from html import escape
import math

import numpy as np

from .features import checked_candidates
from .io import atomic_write_text, unique_rows
from .metrics import (DEFAULT_HIGH_CONFIDENCE, exit_cost, failure_counts, failure_group,
                      full_result, outcome_rates, saving, summarize_policy)


def pilot_summary(rollouts):
    if not rollouts:
        raise ValueError("Empty pilot")
    groups = defaultdict(list)
    for row in rollouts:
        groups[row["dataset"]].append(row)
    by_dataset = {name: _pilot_stats(rows) for name, rows in groups.items()}
    overall = next(iter(by_dataset.values())) if len(groups) == 1 else _pilot_stats(rollouts)
    return {**overall, "by_dataset": by_dataset}


def _oracle_choice(row, labels, short):
    correct, cost, _ = full_result(row, short)
    eligible = (x for x in labels if correct and x["correct"] and exit_cost(x) < cost)
    return min(eligible, key=exit_cost, default=None)


def _pilot_stats(rollouts):
    baselines = {s["policy"]: s for s in compare_policies(rollouts, {})}
    native, short = baselines.pop("full_native"), baselines.pop("full_short")
    lengths = [r["reasoning_token_count"] for r in rollouts]
    percentiles = (25, 50, 75, 90)
    quantiles = {f"p{p}": float(v) for p, v in zip(percentiles, np.percentile(lengths, percentiles))}
    by_pos = defaultdict(list)
    first_token, first_rank = Counter(), Counter()
    earliest_thinking = 0
    flips = dict(always_correct=0, delayed_correct=0, correct_then_wrong=0, always_wrong=0, no_candidates=0)
    oracle, short_oracle = {}, {}
    for row in rollouts:
        labels = checked_candidates(row)
        for rank, item in enumerate(labels, 1):
            by_pos[rank].append(item["correct"])
        first = next((i for i, x in enumerate(labels) if x["correct"]), None)
        if first is None:
            earliest_thinking += row["reasoning_token_count"]
            first_token["none"] += 1
            first_rank["none"] += 1
            flips["always_wrong" if labels else "no_candidates"] += 1
        else:
            earliest_thinking += labels[first]["token_index"]
            first_token[str(labels[first]["token_index"])] += 1
            first_rank[str(first + 1)] += 1
            if any(not x["correct"] for x in labels[first + 1:]):
                flips["correct_then_wrong"] += 1
            else:
                flips["delayed_correct" if first else "always_correct"] += 1
        oracle[row["question_id"]] = _oracle_choice(row, labels, short=False)
        short_oracle[row["question_id"]] = _oracle_choice(row, labels, short=True)
    stats = summarize_policy(rollouts, "conservative_oracle", oracle, short_choices=short_oracle)
    n = len(rollouts)
    forced = [a for r in rollouts for a in r["forced_answers"]]
    bases = ("full_native", "full_short")
    return {
        "n": n, "mean_generated_tokens": native["total_generated_tokens"] / n,
        "mean_reasoning_tokens": sum(lengths) / n, "median_reasoning_tokens": quantiles["p50"],
        "thinking_length_quantiles": quantiles, "full_accuracy": native["accuracy"],
        "full_native": native, "full_short": short, "fixed_policies": baselines,
        "full_short_applicable_rate": short["full_short_applicable_rate"],
        "full_short_not_applicable_rate": short["full_short_not_applicable_rate"],
        "full_short_status_counts": Counter(r["full_short_status"] for r in rollouts if r["full_short_applicable"]),
        "candidate_coverage": sum(bool(r["candidates"]) for r in rollouts) / n,
        "candidate_count_distribution": Counter(str(len(r["candidates"])) for r in rollouts),
        "first_correct_token_distribution": first_token, "first_correct_rank_distribution": first_rank,
        "earliest_correct_thinking_saving": saving(earliest_thinking, sum(lengths)),
        "correctness_flip_counts": flips,
        "truncation_rate": sum(r["truncated"] for r in rollouts) / n,
        "full_status_counts": Counter(r["full_status"] for r in rollouts),
        "forced_status_counts": Counter(x["status"] for x in forced),
        "position_accuracy": {str(i): {"n": len(y), "accuracy": sum(y) / len(y)} for i, y in by_pos.items()},
        "thinking_oracle_saving": {b: stats["vs_" + b]["thinking_token_reduction"] for b in bases},
        "total_oracle_saving": {b: stats["vs_" + b]["token_reduction"] for b in bases},
        "oracle_token_saving": stats["token_reduction"], "oracle": stats,
    }


def choose_threshold(rows, probabilities, full, max_harmful_exit_rate):
    """Among feasible exits, prefer coverage, then lower harm, then higher cutoffs."""
    ordered = sorted(zip(rows, probabilities, strict=True), key=lambda p: p[0]["token_index"])
    # Strictly above 1 represents abstention even for a saturated sigmoid.
    best = dict(threshold=math.nextafter(1., math.inf), coverage=0., **outcome_rates(full, {}))
    best_key = (0., 0., best["threshold"])
    for threshold in sorted({0., *map(float, probabilities)}):
        exits = {}
        for row, prob in ordered:
            if prob >= threshold:
                exits.setdefault(row["question_id"], bool(row["label"]))
        rates = outcome_rates(full, exits)
        harm = rates["harmful_exit_rate"]
        coverage = len(exits) / len(full)
        if harm is None or harm > max_harmful_exit_rate:
            continue
        key = (coverage, -harm, threshold)
        if key > best_key:
            best_key = key
            best = dict(threshold=threshold, coverage=coverage, **rates)
    return best


def fixed_budget_choice(row, budget):
    if budget > row["reasoning_token_count"]:
        return None
    matches = [x for x in row["fixed_answers"] if x["budget"] == budget]
    if len(matches) != 1 or matches[0]["token_index"] != budget:
        raise ValueError(f"Missing or misplaced exact budget {budget} for {row['question_id']}")
    return matches[0]


def natural_budget_choice(row, budget):
    """Return the first observed natural candidate at or after ``budget``.

    This is deliberately an *observed-candidate* policy.  It never looks at
    the eventual reasoning length to decide whether to exit.  A missing
    candidate means that the caller should keep the Full-Native result.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("Natural budget must be a positive integer")
    labels = {item["candidate_id"]: item for item in row.get("forced_answers", [])}
    points = row.get("candidates", [])
    if len(labels) != len(points):
        raise ValueError(f"Candidate/label misalignment for {row.get('question_id')}")
    observed = []
    for point in points:
        cid = point["candidate_id"]
        item = labels.get(cid)
        if item is None or item.get("token_index") != point.get("token_index"):
            raise ValueError(f"Candidate/label misalignment for {row.get('question_id')}")
        observed.append(item)
    for item in sorted(observed, key=lambda value: value["token_index"]):
        if item["token_index"] >= budget:
            return item
    return None


def align_predictions(rollouts, predictions):
    """Strict one-to-one join. Input order and candidate ID order are immaterial."""
    if not rollouts:
        raise ValueError("Empty evaluation set")
    questions = unique_rows(rollouts)
    lookup, folds, thresholds = {}, {}, {}
    names = set()
    for pred in predictions:
        qid, cid = pred["question_id"], pred["candidate_id"]
        key = (qid, cid)
        fold, threshold = pred["fold"], pred["threshold"]
        if (key in lookup or qid not in questions or type(fold) is not int or fold < 0
                or type(cid) is not int or type(pred["token_index"]) is not int
                or fold != folds.setdefault(qid, fold) or threshold != thresholds.setdefault(fold, threshold)
                or not 0 <= pred["probability"] <= 1
                or not 0 <= threshold <= math.nextafter(1., math.inf)):
            raise ValueError(f"Duplicate or inconsistent prediction for {key}")
        lookup[key] = pred
        names.add(pred["feature"])
    if len(names) > 1:
        raise ValueError("Supply one probe per OOF file")
    aligned = {}
    for qid, row in questions.items():
        pairs = []
        for item in checked_candidates(row):
            key = (qid, item["candidate_id"])
            pred = lookup.pop(key, None)
            if (not pred or pred["token_index"] != item["token_index"]
                    or pred["cache_key"] != row["cache_key"]):
                raise ValueError(f"Missing or misaligned prediction for {key}")
            pairs.append((item, pred))
        aligned[qid] = pairs
    if lookup:
        raise ValueError("Unexpected candidate predictions")
    return aligned


def replay_policy(pairs, threshold=None):
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("Fixed threshold must be between 0 and 1")
    for item, pred in pairs:
        cutoff = pred["threshold"] if threshold is None else threshold
        if pred["probability"] >= cutoff:
            return {**item, "exit_probability": pred["probability"]}
    return None


def replay_probe_budget(pairs, budget, threshold=None):
    """Replay a probe with a hard natural-candidate budget.

    Candidates are traversed in observed token order.  The first candidate
    whose calibrated probability reaches the threshold *or* whose token index
    reaches the budget is selected.  The absence of such an observed point is
    an abstention, which the caller charges as Full-Native.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("Probe budget must be a positive integer")
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("Fixed threshold must be between 0 and 1")
    for item, pred in sorted(pairs, key=lambda pair: pair[0]["token_index"]):
        cutoff = pred["threshold"] if threshold is None else threshold
        # The budget is evaluated only at an observed natural candidate.  It
        # does not synthesize a hidden, future checkpoint at exactly B.
        if pred["probability"] >= cutoff or item["token_index"] >= budget:
            return {**item, "exit_probability": pred["probability"],
                    "budget_triggered": item["token_index"] >= budget and pred["probability"] < cutoff}
    return None


def evaluate_budget_policies(rollouts, predictions, natural_budgets=(), probe_budgets=(),
                             threshold=None, high_confidence_threshold=DEFAULT_HIGH_CONFIDENCE):
    """Evaluate natural and probe-budget policies through one replay entry point."""
    return compare_policies(rollouts, predictions, threshold, high_confidence_threshold,
                            natural_budgets, probe_budgets)


def compare_policies(rollouts, predictions, threshold=None,
                     high_confidence_threshold=DEFAULT_HIGH_CONFIDENCE,
                     natural_budgets=(), probe_budgets=()):
    if not rollouts:
        raise ValueError("Empty evaluation set")
    if any("full_short_applicable" not in r or "fixed_budgets" not in r for r in rollouts):
        raise ValueError("Missing Full-Short or fixed_budgets. Recollect rollouts in a new directory.")
    for row in rollouts:
        applicable = row["close_token_count"] == 1
        if row["full_short_applicable"] is not applicable:
            raise ValueError(f"Inconsistent Full-Short applicability for {row['question_id']}")
        if applicable:
            status, length = row.get("full_short_status"), row.get("full_short_generated_length")
            if (status not in ("correct", "incorrect", "parse_failed", "truncated")
                    or row.get("full_short_correct") is not (status == "correct")
                    or type(length) is not int or length < 1):
                raise ValueError(f"Inconsistent Full-Short result for {row['question_id']}")
    no_exits = dict.fromkeys(unique_rows(rollouts))
    choices = {"full_native": no_exits, "full_short": no_exits}
    # A pooled budget is identifiable only if every collection configured it.
    budgets = set.intersection(*(set(r["fixed_budgets"]) for r in rollouts))
    for b in sorted(budgets):
        choices[f"fixed_{b}"] = {r["question_id"]: fixed_budget_choice(r, b) for r in rollouts}
    aligned_predictions = {}
    for name, records in predictions.items():
        aligned = align_predictions(rollouts, records)
        if name in choices or any(x["feature"] != name for x in records):
            raise ValueError("Incorrect policy name")
        choices[name] = {qid: replay_policy(pairs, threshold) for qid, pairs in aligned.items()}
        aligned_predictions[name] = aligned

    for budget in natural_budgets:
        if type(budget) is not int or budget < 1:
            raise ValueError("Natural budgets must be positive integers")
        name = f"natural_{budget}"
        if name in choices:
            raise ValueError(f"Duplicate policy name {name}")
        choices[name] = {r["question_id"]: natural_budget_choice(r, budget) for r in rollouts}

    for budget in probe_budgets:
        if type(budget) is not int or budget < 1:
            raise ValueError("Probe budgets must be positive integers")
        for probe_name, aligned in aligned_predictions.items():
            name = f"{probe_name}_budget_{budget}"
            if name in choices:
                raise ValueError(f"Duplicate policy name {name}")
            choices[name] = {
                qid: replay_probe_budget(pairs, budget, threshold)
                for qid, pairs in aligned.items()
            }
    results = []
    for name, decisions in choices.items():
        confidence = (high_confidence_threshold
                      if name in predictions or any(name == f"{probe}_budget_{budget}"
                                                    for probe in predictions
                                                    for budget in probe_budgets)
                      else None)
        stats = summarize_policy(rollouts, name, decisions, high_confidence_threshold=confidence)
        if name in predictions:
            stats["threshold"] = threshold if threshold is not None else "per_fold"
            stats["fold_thresholds"] = {p["fold"]: p["threshold"] for p in predictions[name]}
        elif any(name == f"{probe}_budget_{budget}" for probe in predictions for budget in probe_budgets):
            probe_name = name.rsplit("_budget_", 1)[0]
            stats["threshold"] = threshold if threshold is not None else "per_fold"
            stats["fold_thresholds"] = {p["fold"]: p["threshold"] for p in predictions[probe_name]}
        results.append(stats)
    return results


def failure_cases(rollouts, predictions, threshold=None):
    aligned = align_predictions(rollouts, predictions)
    cases = []
    for row in rollouts:
        pairs = aligned[row["question_id"]]
        choice = replay_policy(pairs, threshold)
        if choice and row["full_correct"] and not choice["correct"]:
            cases.append((row, pairs, choice, threshold))
    return cases


def write_failure_html(cases, path, high_confidence_threshold=DEFAULT_HIGH_CONFIDENCE):
    counts = failure_counts([case[2] for case in cases], high_confidence_threshold)
    groups = defaultdict(list)
    for case in cases:
        groups[failure_group(case[2], high_confidence_threshold)].append(case)
    parts = ["""<!doctype html><html lang="zh"><meta charset="utf-8"><title>Failure Cases</title>
<style>body{max-width:1100px;margin:2rem auto;font:16px/1.6 system-ui;padding:1rem}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8fb;padding:1em}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:.4rem}
.actual-error,mark{background:#ffd6d6;color:#781919}td{overflow-wrap:anywhere}
summary{cursor:pointer;font-weight:bold;padding:.8rem;background:#eef3fa;margin-top:1rem}</style>
<h1>Failure Cases · 有害退出</h1>""", f"""<p>全部有害退出 {len(cases)} 例，含有效错答
{counts['valid_wrong_answer_count']} 例，其中高置信度错答 {counts['high_confidence_wrong_exit_count']} 例。
解析失败 {counts['parse_failure_count']} 例，截断 {counts['truncation_count']} 例。</p>
<p>按首次触发时的预测概率分类。高置信度界限为 {high_confidence_threshold}，不改变策略退出阈值。</p>"""]
    for group, title in (("high_confidence_wrong", "高置信度错答"), ("incorrect", "其他有效错答"),
                         ("parse_failed", "解析失败"), ("truncated", "截断")):
        opened = " open" if group == "high_confidence_wrong" else ""
        parts.append(f"<details{opened}><summary>{title} · {len(groups[group])} 例</summary>")
        for case in groups[group]:
            parts.append(_case_html(*case))
        parts.append("</details>")
    atomic_write_text(path, "\n".join(parts) + "</html>")


def _case_html(row, pairs, choice, override):
    parts = []
    point = next(c for c in row["candidates"] if c["candidate_id"] == choice["candidate_id"])
    t = point["char_end"]
    trace = row["reasoning"]
    features = {c["candidate_id"]: c["entropy"] for c in row["candidate_features"]}
    parts.append(f"""<section><h2>{escape(row['question_id'])}</h2>
<p>首次退出概率 {choice['exit_probability']} · 判分 {escape(choice['status'])}</p><p>{escape(row['question'])}</p>
<p>标准答案 {escape(row['reference_answer'])} · 完整回答 {escape(row['full_answer'])}</p>
<pre>{escape(trace[:t])}<mark>← 错误退出 · token {choice['token_index']}</mark>{escape(trace[t:])}</pre>
<h3>最终回答</h3><pre>{escape(row['final_segment'])}</pre>
<p>注入后缀</p><pre>{escape(row['forced_exit_suffix'])}</pre>
<table><tr><th>候选</th><th>Token</th><th>折</th><th>概率</th><th>退出阈值</th>
<th>熵</th><th>判分</th><th>强制回答续写</th></tr>""")
    for item, pred in pairs:
        cid = item["candidate_id"]
        css = "actual-error" if cid == choice["candidate_id"] else ""
        cutoff = pred["threshold"] if override is None else override
        parts.append(f"""<tr class="{css}"><td>{cid}</td><td>{item['token_index']}</td>
<td>{pred['fold']}</td><td>{pred['probability']:.5f}</td><td>{cutoff:.5f}</td>
<td>{features[cid]:.4f}</td><td>{escape(item['status'])}</td>
<td><pre>{escape(item['answer_text'])}</pre></td></tr>""")
    parts.append("</table></section>")
    return "\n".join(parts)
