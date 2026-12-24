"""Oracle, exact budgets and strict OOF replay in observed token order."""
from collections import Counter, defaultdict
from html import escape
import math
from statistics import median

from .config import BUDGETS
from .features import checked_candidates
from .io import atomic_write_text, unique_rows
from .metrics import exit_cost, outcome_rates, summarize_policy


def pilot_summary(rollouts):
    if not rollouts:
        raise ValueError("Empty pilot")
    unique_rows(rollouts)
    lengths = [r["generated_length"] for r in rollouts]
    by_pos = defaultdict(list)
    oracle = {}
    for row in rollouts:
        labels = checked_candidates(row)
        for rank, item in enumerate(labels, 1):
            by_pos[rank].append(item["correct"])
        eligible = [x for x in labels if row["full_correct"] and x["correct"]
                    and exit_cost(x) < row["generated_length"]]
        oracle[row["question_id"]] = min(eligible, key=exit_cost, default=None)
    stats = summarize_policy(rollouts, "conservative_oracle", oracle)
    n = len(rollouts)
    forced = [a for r in rollouts for a in r["forced_answers"]]
    return {
        "n": n, "mean_generated_tokens": sum(lengths) / n,
        "mean_reasoning_tokens": sum(r["reasoning_token_count"] for r in rollouts) / n,
        "median_reasoning_tokens": median(r["reasoning_token_count"] for r in rollouts),
        "full_accuracy": sum(r["full_correct"] for r in rollouts) / n,
        "candidate_coverage": sum(bool(r["candidates"]) for r in rollouts) / n,
        "truncation_rate": sum(r["truncated"] for r in rollouts) / n,
        "full_status_counts": Counter(r["full_status"] for r in rollouts),
        "forced_status_counts": Counter(x["status"] for x in forced),
        "position_accuracy": {str(i): {"n": len(y), "accuracy": sum(y) / len(y)} for i, y in by_pos.items()},
        "oracle_token_saving": stats["token_reduction"], "oracle": stats,
    }


def choose_threshold(rows, probabilities, full, max_harmful_exit_rate):
    """Maximize first-crossing coverage under the validation harm cap."""
    ordered = sorted(zip(rows, probabilities, strict=True), key=lambda p: p[0]["token_index"])
    # Strictly above 1 represents abstention even for a saturated sigmoid.
    best = dict(threshold=math.nextafter(1., math.inf), coverage=0., **outcome_rates(full, {}))
    for threshold in sorted({0., *map(float, probabilities)}):
        exits = {}
        for row, prob in ordered:
            if prob >= threshold:
                exits.setdefault(row["question_id"], bool(row["label"]))
        rates = outcome_rates(full, exits)
        harm = rates["harmful_exit_rate"]
        coverage = len(exits) / len(full)
        if harm is not None and harm <= max_harmful_exit_rate and coverage > best["coverage"]:
            best = dict(threshold=threshold, coverage=coverage, **rates)
    return best


def fixed_budget_choice(row, budget):
    if budget > row["reasoning_token_count"]:
        return None
    matches = [x for x in row["fixed_answers"] if x["budget"] == budget]
    if len(matches) != 1 or matches[0]["token_index"] != budget:
        raise ValueError(f"Missing or misplaced exact budget {budget} for {row['question_id']}")
    return matches[0]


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
            return item
    return None


def compare_policies(rollouts, predictions, threshold=None):
    if not rollouts:
        raise ValueError("Empty evaluation set")
    choices = {"full_reasoning": {r["question_id"]: None for r in rollouts}}
    for b in BUDGETS:
        choices[f"fixed_{b}"] = {r["question_id"]: fixed_budget_choice(r, b) for r in rollouts}
    for name, records in predictions.items():
        aligned = align_predictions(rollouts, records)
        if name in choices or any(x["feature"] != name for x in records):
            raise ValueError("Incorrect policy name")
        choices[name] = {qid: replay_policy(pairs, threshold) for qid, pairs in aligned.items()}
    results = []
    for name, decisions in choices.items():
        stats = summarize_policy(rollouts, name, decisions)
        if name in predictions:
            stats["threshold"] = threshold if threshold is not None else "per_fold"
            stats["fold_thresholds"] = {p["fold"]: p["threshold"] for p in predictions[name]}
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


def write_failure_html(cases, path):
    parts = ["""<!doctype html><html lang="zh"><meta charset="utf-8"><title>Failure Cases</title>
<style>body{max-width:1100px;margin:2rem auto;font:16px/1.6 system-ui;padding:1rem}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8fb;padding:1em}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:.4rem}
.actual-error,mark{background:#ffd6d6;color:#781919}td{overflow-wrap:anywhere}</style>
<h1>Failure Cases · 首次错误退出</h1>""", f"<p>共 {len(cases)} 例</p>"]
    for row, pairs, choice, override in cases:
        point = next(c for c in row["candidates"] if c["candidate_id"] == choice["candidate_id"])
        t = point["char_end"]
        trace = row["reasoning"]
        features = {c["candidate_id"]: c["entropy"] for c in row["candidate_features"]}
        parts.append(f"""<section><h2>{escape(row['question_id'])}</h2><p>{escape(row['question'])}</p>
<p>标准答案 {escape(row['reference_answer'])} · 完整回答 {escape(row['full_answer'])}</p>
<pre>{escape(trace[:t])}<mark>← 错误退出 · token {choice['token_index']}</mark>{escape(trace[t:])}</pre>
<h3>最终回答</h3><pre>{escape(row['final_segment'])}</pre>
<p>注入后缀</p><pre>{escape(row['forced_exit_suffix'])}</pre>
<table><tr><th>候选</th><th>Token</th><th>折</th><th>概率</th><th>阈值</th>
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
    atomic_write_text(path, "\n".join(parts) + "</html>")
