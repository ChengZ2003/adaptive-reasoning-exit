"""Pilot statistics, thresholds, replay and offline failure-case HTML."""
from __future__ import annotations

from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Any, Iterable, Optional, Union, List, Dict

from .answer import answers_equal
from .io import write_json, write_jsonl
from .metrics import summarize_policy


def candidate_rows(rollouts: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rollout in rollouts:
        feature_map = {int(item.get("candidate_id", -1)): item for item in rollout.get("candidate_features", [])}
        for item in rollout.get("forced_answers", []):
            feature = feature_map.get(int(item.get("candidate_id", 0)), {})
            rows.append({
                "question_id": str(rollout["question_id"]),
                "candidate_id": int(item.get("candidate_id", 0)),
                "token_index": int(item.get("token_index", 0)),
                "generated_length": int(rollout.get("generated_length", 0)),
                "label": int(bool(item.get("correct", False))),
                "full_correct": int(bool(rollout.get("full_correct", False))),
                "reasoning": rollout.get("reasoning", ""),
                "candidate": item,
                "question": rollout.get("question", ""),
                "reference_answer": rollout.get("reference_answer", ""),
                "hidden_states": feature.get("hidden_states", {}),
                "entropy": feature.get("entropy"),
            })
    return rows


def candidate_coverage(rollouts: list[dict[str, Any]]) -> float:
    return sum(bool(row.get("candidates")) for row in rollouts) / len(rollouts) if rollouts else 0.0


def pilot_summary(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = [int(r.get("generated_length", 0)) for r in rollouts]
    forced = candidate_rows(rollouts)
    by_pos: dict[int, list[int]] = defaultdict(list)
    for row in forced:
        by_pos[row["candidate_id"]].append(row["label"])
    position_accuracy = {str(k): sum(v) / len(v) for k, v in sorted(by_pos.items())}
    oracle_savings: list[float] = []
    for rollout in rollouts:
        if not rollout.get("full_correct"):
            continue
        correct = [x for x in rollout.get("forced_answers", []) if x.get("correct")]
        if correct:
            used = min(int(x.get("token_index", rollout.get("generated_length", 0))) for x in correct)
            full = max(1, int(rollout.get("generated_length", 1)))
            oracle_savings.append((full - used) / full)
    return {
        "n": len(rollouts),
        "mean_reasoning_tokens": sum(lengths) / len(lengths) if lengths else 0.0,
        "median_reasoning_tokens": sorted(lengths)[len(lengths) // 2] if lengths else 0,
        "full_accuracy": sum(bool(r.get("full_correct")) for r in rollouts) / len(rollouts) if rollouts else 0.0,
        "candidate_coverage": candidate_coverage(rollouts),
        "truncation_rate": sum(bool(r.get("truncated")) for r in rollouts) / len(rollouts) if rollouts else 0.0,
        "position_accuracy": position_accuracy,
        "oracle_token_saving": sum(oracle_savings) / len(oracle_savings) if oracle_savings else 0.0,
    }


def choose_threshold(
    probabilities: list[float],
    labels: list[int],
    full_correct: list[int],
    max_harmful_exit_rate: float = 0.05,
    question_ids: Optional[List[str]] = None,
    candidate_ids: Optional[List[int]] = None,
) -> dict[str, float]:
    """Choose a threshold on an internal validation split.

    When question/candidate IDs are supplied, each question contributes at most
    one simulated exit, namely its first candidate reaching the threshold. This
    matches the online replay rule and prevents later candidates from weighting a
    question multiple times during calibration.
    """
    if not (len(probabilities) == len(labels) == len(full_correct)):
        raise ValueError("probabilities, labels and full_correct must have equal lengths")
    if question_ids is not None and len(question_ids) != len(probabilities):
        raise ValueError("question_ids length must match probabilities")
    if candidate_ids is not None and len(candidate_ids) != len(probabilities):
        raise ValueError("candidate_ids length must match probabilities")
    question_ids = question_ids or [str(i) for i in range(len(probabilities))]
    candidate_ids = candidate_ids or list(range(len(probabilities)))
    unique_questions = set(question_ids)
    candidates = sorted(set([0.0, 1.0] + [round(p, 6) for p in probabilities]))
    best = {"threshold": 1.0, "coverage": 0.0, "accuracy": 0.0, "harmful_exit_rate": 0.0}
    for threshold in candidates:
        first: dict[str, int] = {}
        for i, (qid, cid, prob) in enumerate(zip(question_ids, candidate_ids, probabilities)):
            if prob >= threshold and (qid not in first or cid < candidate_ids[first[qid]]):
                first[qid] = i
        exits = sorted(first.values(), key=lambda i: (question_ids[i], candidate_ids[i]))
        if not exits:
            continue
        correct = [labels[i] for i in exits]
        harmful = [i for i in exits if full_correct[i] and not labels[i]]
        harmful_rate = len(harmful) / len(exits)
        if harmful_rate <= max_harmful_exit_rate:
            candidate = {"threshold": threshold, "coverage": len(exits) / max(1, len(unique_questions)), "accuracy": sum(correct) / len(correct), "harmful_exit_rate": harmful_rate}
            if candidate["coverage"] > best["coverage"] or (candidate["coverage"] == best["coverage"] and threshold < best["threshold"]):
                best = candidate
    return best


def replay_policy(
    rollout: dict[str, Any], probabilities: list[float], threshold: float, policy_name: str,
) -> dict[str, Any]:
    forced = rollout.get("forced_answers", [])
    exit_index = None
    for idx, prob in enumerate(probabilities[:len(forced)]):
        if prob >= threshold:
            exit_index = idx
            break
    if exit_index is None:
        return {"exited": False, "used_tokens": int(rollout.get("generated_length", 0)), "correct": bool(rollout.get("full_correct", False)), "forced_correct": bool(rollout.get("full_correct", False)), "policy": policy_name}
    item = forced[exit_index]
    return {
        "exited": True,
        "candidate_id": int(item.get("candidate_id", exit_index)),
        "used_tokens": int(item.get("token_index", rollout.get("generated_length", 0))),
        "correct": bool(item.get("correct", False)),
        "forced_correct": bool(item.get("correct", False)),
        "policy": policy_name,
        "probability": float(probabilities[exit_index]),
    }



def fixed_budget_choice(rollout: dict[str, Any], budget_tokens: int) -> dict[str, Any]:
    """Choose the first candidate within a fixed generated-token budget."""
    forced = rollout.get("forced_answers", [])
    for item in forced:
        if int(item.get("token_index", 0)) <= budget_tokens:
            return {"exited": True, "candidate_id": int(item.get("candidate_id", 0)), "used_tokens": int(item.get("token_index", budget_tokens)), "correct": bool(item.get("correct", False)), "forced_correct": bool(item.get("correct", False)), "policy": f"fixed_{budget_tokens}"}
    return {"exited": False, "used_tokens": int(rollout.get("generated_length", budget_tokens)), "correct": bool(rollout.get("full_correct", False)), "forced_correct": bool(rollout.get("full_correct", False)), "policy": f"fixed_{budget_tokens}"}


def length_choice(rollout: dict[str, Any], budget_fraction: float) -> dict[str, Any]:
    return fixed_budget_choice(rollout, max(1, int(float(rollout.get("generated_length", 1)) * budget_fraction)))


def compare_policies(rollouts: list[dict[str, Any]], predictions: dict[str, Any], threshold: float, fixed_fraction: float = 0.5) -> list[dict[str, Any]]:
    """Summarise Full, Fixed and any supplied probe policies.

    ``predictions`` accepts either ``question_id -> [probabilities]`` for a single
    probe or ``policy -> question_id -> [probabilities]`` for Length/Entropy/Linear/
    MLP side-by-side analysis.
    """
    choices_by_policy: dict[str, dict[str, dict[str, Any]]] = {"full_reasoning": {}, "fixed_budget": {}}
    nested = bool(predictions) and all(isinstance(value, dict) for value in predictions.values())
    policy_predictions = predictions if nested else {"probe": predictions}
    for policy in policy_predictions:
        choices_by_policy[str(policy)] = {}
    for rollout in rollouts:
        qid = str(rollout["question_id"])
        choices_by_policy["full_reasoning"][qid] = {
            "exited": False, "used_tokens": int(rollout.get("generated_length", 0)),
            "correct": bool(rollout.get("full_correct", False)), "forced_correct": bool(rollout.get("full_correct", False)),
        }
        choices_by_policy["fixed_budget"][qid] = length_choice(rollout, fixed_fraction)
        for policy, prediction_map in policy_predictions.items():
            choices_by_policy[str(policy)][qid] = replay_policy(
                rollout, prediction_map.get(qid, []), threshold, str(policy),
            )
    return [summarize_policy(rollouts, policy, choices) for policy, choices in choices_by_policy.items()]


def failure_cases(rollouts: list[dict[str, Any]], predictions: dict[str, list[float]], threshold: float) -> list[dict[str, Any]]:
    cases = []
    for rollout in rollouts:
        qid = str(rollout["question_id"])
        # Preserve candidate order from the rollout. Missing predictions mean the
        # policy cannot exit and therefore cannot create a false failure case.
        decision = replay_policy(rollout, predictions.get(qid, []), threshold, "probe")
        if decision.get("exited") and not decision.get("forced_correct") and rollout.get("full_correct"):
            cases.append({"rollout": rollout, "decision": decision, "probabilities": predictions.get(qid, [])})
    return cases


def write_failure_html(cases: list[dict[str, Any]], path: Union[str, Path], title: str = "Failure Cases") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for idx, case in enumerate(cases, 1):
        rollout = case["rollout"]
        decision = case["decision"]
        probs = case.get("probabilities", [])
        candidate_rows_html = []
        for j, item in enumerate(rollout.get("forced_answers", [])):
            is_exit = j == decision.get("candidate_id")
            candidate_feature = next((f for f in rollout.get("candidate_features", []) if int(f.get("candidate_id", -1)) == int(item.get("candidate_id", j))), {})
            candidate_rows_html.append(
                "<tr class='%s'><td>%s</td><td>%s</td><td>%.4f</td><td>%s</td><td>%s</td><td><pre>%s</pre></td></tr>" % (
                    "actual-error" if is_exit else "", j, item.get("token_index", ""), probs[j] if j < len(probs) else float("nan"),
                    candidate_feature.get("entropy", ""), "correct" if item.get("correct") else "wrong", escape(str(item.get("answer_text", ""))),
                )
            )
        blocks.append(f"""
<section><h2>Case {idx} · question_id={escape(str(rollout.get('question_id')))}</h2>
<p><b>Question</b></p><p>{escape(str(rollout.get('question', '')))}</p>
<p><b>Reference answer</b> {escape(str(rollout.get('reference_answer', '')))} · <b>Full answer</b> {escape(str(rollout.get('full_answer', '')))} · full correct={rollout.get('full_correct')}</p>
<p class='warning'>First threshold crossing at candidate {decision.get('candidate_id')} with probability {decision.get('probability', float('nan')):.4f}. Forced answer is wrong, while the full rollout is correct.</p>
<h3>Full reasoning trajectory</h3><pre>{escape(str(rollout.get('reasoning', '')))}</pre>
<h3>Candidate replay</h3><table><thead><tr><th>candidate</th><th>token</th><th>probability</th><th>entropy</th><th>forced result</th><th>forced answer text</th></tr></thead><tbody>{''.join(candidate_rows_html)}</tbody></table></section>""")
    html = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{escape(title)}</title>
<style>body{{font-family:system-ui;max-width:1100px;margin:2rem auto;line-height:1.45}} pre{{white-space:pre-wrap;background:#f6f7f9;padding:1rem;border-radius:6px}} table{{border-collapse:collapse;width:100%}} th,td{{border:1px solid #ddd;padding:.4rem;vertical-align:top}} .actual-error{{background:#ffd9d9}} .warning{{background:#fff2cc;padding:.7rem;border-left:4px solid #e6a700}}</style></head><body><h1>{escape(title)}</h1><p>Generated offline from cached rollouts and probe predictions.</p>{''.join(blocks)}</body></html>"""
    path.write_text(html, encoding="utf-8")
