"""Metrics shared by pilot and failure analysis."""
from __future__ import annotations
from typing import Any, Iterable


def safe_mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def summarize_policy(rows: list[dict[str, Any]], policy: str, choices: dict[str, dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    exited = [r for r in rows if choices.get(str(r["question_id"]), {}).get("exited", False)]
    correct = [bool(choices.get(str(r["question_id"]), {}).get("correct", r.get("full_correct", False))) for r in rows]
    harmful = [r for r in exited if r.get("full_correct", False) and not choices[str(r["question_id"])].get("forced_correct", False)]
    reductions = []
    for row in rows:
        c = choices.get(str(row["question_id"]), {})
        full_len = max(1, int(row.get("generated_length", row.get("full_length", 1))))
        used_len = int(c.get("used_tokens", full_len))
        reductions.append(max(0.0, (full_len - used_len) / full_len))
    return {
        "policy": policy,
        "n": n,
        "accuracy": sum(correct) / n if n else 0.0,
        "exit_rate": len(exited) / n if n else 0.0,
        "token_reduction": safe_mean(reductions),
        "harmful_exit_count": len(harmful),
        "harmful_exit_rate": len(harmful) / len(exited) if exited else 0.0,
    }
