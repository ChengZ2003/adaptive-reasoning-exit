"""Grade only the answer region, with explicit failures and no eval of model text."""
from dataclasses import replace
from fractions import Fraction
import re

_HASH = re.compile(r"####[ \t]*([^\n]+)")
_BOX = re.compile(r"\\boxed\s*\{")
_FINAL = re.compile(r"(?:\*\*(?:final )?answer:\*\*|(?:final )?answer\s*(?:is|:|=))\s*([^\n]+)", re.I)
_NUMBER = r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
_UNITS = r"(?:dollars?|cents?|usd|kg|g|km|m|cm|mm|lbs?|oz|miles?|feet|ft|inches|hours?|minutes?|seconds?|days?|years?|liters?|apples?|clips?|people|books?)"
_GSM_UNIT = re.compile(rf"(?<![a-z])({_UNITS})(?:\^([23]))?$", re.I)
_COUNT = re.compile(rf"({_NUMBER})[ \t]+([a-z]{{3,}})", re.I | re.ASCII)
_MATH_WORDS = {"plus", "minus", "times", "equals", "cos", "sin", "tan", "log", "abs", "mod", "over",
               "percent", "dozen", "hundred", "thousand", "million", "billion", "trillion"}


def normalize_answer(text):
    text = str(text).strip().strip(" \t\n$。").rstrip(".,")
    return text.replace(r"\%", "%").replace("−", "-").strip()


def _last_box(text):
    match = list(_BOX.finditer(text))[-1]
    level = 1
    for i in range(match.end(), len(text)):
        if text[i - 1] == "\\":
            continue
        level += (text[i] == "{") - (text[i] == "}")
        if not level:
            return text[match.end():i]
    return ""


def extract_final_answer(text):
    """Input must be an isolated final segment, never the thinking trace."""
    if not text:
        return ""
    if _BOX.search(text):
        return normalize_answer(_last_box(text))
    for pattern in (_HASH, _FINAL):
        matches = pattern.findall(text)
        if matches:
            return normalize_answer(matches[-1])
    return normalize_answer(text)


def extract_reference_answer(text):
    matches = _HASH.findall(text)
    return extract_final_answer(matches[-1] if matches else text)


def _strip_gsm_unit(value):
    """Keep unit abbreviations, but don't treat attached variables or arbitrary powers as units."""
    unit = _GSM_UNIT.search(value)
    if unit:
        name, power = unit.groups()
        prefix = value[:unit.start()]
        if power and name.lower() not in {"m", "km", "cm", "mm"}:
            return value
        if len(name) > 1 or prefix.endswith(" "):
            return prefix.strip()

    # Extend the known units only for a single number and a separate count noun.
    match = _COUNT.fullmatch(value)
    if not match:
        return value
    number, word = match.groups()
    word = word.lower()
    if word in _MATH_WORDS or word.removesuffix("s") in _MATH_WORDS or not re.search("[aeiou]", word):
        return value
    plural = word.endswith("s") or word in {"children", "men", "women", "sheep", "fish"}
    # A bare word after 1 can also be an operator or a symbol, e.g. "1 squared".
    singular = number == "1" and word in {"student", "marble", "ticket", "notebook", "child", "person"}
    return number if plural or singular else value


def _numeric(value, allow_units):
    if allow_units:
        # TeX can tighten a thousands comma or add a space before a unit.
        value = re.sub(r"(?<=\d),\\!(?=\d)", ",", value)
        value = re.sub(r"(?<=\d)\\[ \t]+(?=\\(?:text|mathrm)\{)", " ", value)
        # Let _NUMBER enforce groups of three. Never join arbitrary spaced digits.
        value = re.sub(r"(?<=\d)[ \t]*\\,[ \t]*(?=\d)", ",", value)
    value = value.replace(r"\,", " ").replace(r"\$", "").strip()
    value = re.sub(r"^([-+]?)\s*[$£€]\s*", r"\1", value)
    if allow_units or r"\text{" in value or r"\mathrm{" in value:
        value = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r" \1", value).strip()
        if allow_units:
            value = _strip_gsm_unit(value)
        else:
            value = re.sub(rf"\s*{_UNITS}(?:\^?[23])?$", "", value, flags=re.I).strip()
    value = re.sub(r"^([+-]?)\\[dt]?frac\{([+-]?\d+)\}\{(\d+)\}$", r"\1\2/\3", value)
    match = re.fullmatch(rf"({_NUMBER})(?:\s*/\s*({_NUMBER}))?\s*(%?)", value)
    if not match:
        return None
    try:
        numerator, denominator, percent = match.groups()
        return (Fraction(numerator.replace(",", "")) / Fraction((denominator or "1").replace(",", ""))
                / (100 if percent else 1))
    except (ZeroDivisionError, ValueError):
        return None


def _compare(prediction, reference, tolerance, dataset):
    p, r = normalize_answer(prediction), normalize_answer(reference)
    if not p or not r:
        return None
    gsm = dataset.lower().startswith("gsm")
    left, right = _numeric(p, gsm), _numeric(r, gsm)
    if left is not None and right is not None:
        return abs(left - right) <= tolerance
    if gsm:
        return None
    from math_verify import LatexExtractionConfig, parse, verify

    # A bare symbol such as m in 2m may be an algebraic variable.
    config = LatexExtractionConfig()
    config = replace(config, normalization_config=replace(config.normalization_config, units=False))

    def expression(value):
        return parse("$" + value + "$", extraction_config=[config],
                     fallback_mode="no_fallback")

    gold, predicted = expression(r), expression(p)
    if not gold or not predicted:
        return None
    return bool(verify(gold, predicted))


def answers_equal(prediction, reference, tolerance=1e-6, dataset="math500"):
    if dataset.lower().startswith("gsm"):
        prediction = extract_final_answer(str(prediction))
        reference = extract_reference_answer(str(reference))
    return _compare(prediction, reference, tolerance, dataset) is True


def grade(answer_region, reference, dataset, truncated, tolerance=1e-6):
    answer = extract_final_answer(answer_region)
    if truncated:
        return answer, "truncated"
    correct = _compare(answer, reference, tolerance, dataset)
    if correct is None:
        return answer, "parse_failed"
    return answer, "correct" if correct else "incorrect"
