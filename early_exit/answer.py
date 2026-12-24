"""Answer extraction and grading for GSM8K/MATH style numeric answers."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re
from typing import Any, Optional, Union

_BOXED = re.compile(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", re.S)
_HASH = re.compile(r"####\s*([^\n]+)")
_FINAL = re.compile(r"(?:final answer|answer)\s*(?:is|:|=)\s*([^\n]+)", re.I)
_NUMBER = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*[-+]?\d+)?%?")


def extract_reference_answer(text: str) -> str:
    """Extract a dataset answer, preferring the GSM8K ``####`` marker."""
    match = _HASH.search(text or "")
    if match:
        return normalize_answer(match.group(1))
    return extract_final_answer(text)


def extract_final_answer(text: str) -> str:
    text = text or ""
    matches = list(_BOXED.finditer(text))
    if matches:
        return normalize_answer(matches[-1].group(1))
    matches = list(_HASH.finditer(text))
    if matches:
        return normalize_answer(matches[-1].group(1))
    matches = list(_FINAL.finditer(text))
    if matches:
        return normalize_answer(matches[-1].group(1))
    numbers = list(_NUMBER.finditer(text))
    return normalize_answer(numbers[-1].group(0)) if numbers else normalize_answer(text)


def normalize_answer(value: Any) -> str:
    value = "" if value is None else str(value)
    value = value.strip()
    value = value.replace("$", "").replace("\\,", ",")
    value = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", value)
    value = value.replace("\\%", "%")
    value = value.strip().strip("` \t\n.,;:。；，")
    value = re.sub(r"\s+", " ", value)
    return value


def _numeric(value: str) -> Optional[Union[Decimal, Fraction]]:
    value = normalize_answer(value).replace(",", "").replace(" ", "")
    if value.endswith("%"):
        inner = _numeric(value[:-1])
        if inner is not None:
            return inner / 100
    if re.fullmatch(r"[-+]?\d+/[-+]?\d+", value):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            return None
    try:
        return Decimal(value)
    except InvalidOperation:
        return None


def answers_equal(prediction: str, reference: str, tolerance: float = 1e-6) -> bool:
    p, r = normalize_answer(prediction), normalize_answer(reference)
    if not p or not r:
        return p == r
    np, nr = _numeric(p), _numeric(r)
    if np is not None and nr is not None:
        try:
            return abs(float(np) - float(nr)) <= tolerance
        except (OverflowError, ValueError):
            pass
    compact = lambda x: re.sub(r"[^a-z0-9]+", "", x.lower())
    return compact(p) == compact(r)
