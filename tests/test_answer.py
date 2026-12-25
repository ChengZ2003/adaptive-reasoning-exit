import pytest

from early_exit.answer import answers_equal, extract_final_answer, extract_reference_answer, grade


def test_extract_boxed_and_gsm_marker():
    assert extract_final_answer("work then \\boxed{42}") == "42"
    assert extract_reference_answer("steps\n#### 1,200") == "1,200"


def test_markdown_answer_heading_preserves_the_expression():
    assert grade("work\n**Answer:** 2", "2", "math500", False) == ("2", "correct")
    assert grade("**Final Answer:** 2x", "2", "math500", False)[1] != "correct"
    assert grade("**Answer:** 2 + 3", "2", "gsm8k", False)[1] == "parse_failed"
    assert grade("**Answer:** The race took 223 seconds.", "223", "gsm8k", False)[1] == "parse_failed"
    assert grade("**Answer:** 2", "2", "math500", True)[1] == "truncated"
    assert extract_final_answer("**Answer:** 1\nAnswer: 2") == "2"
    assert extract_final_answer(r"\boxed{1} **Answer:** 2") == "1"


def test_numeric_fraction_percent():
    assert answers_equal("1/2", "0.5")
    assert answers_equal("50%", "0.5")
    assert answers_equal("$1,200", "1200")


def test_nested_box_and_strict_math():
    assert extract_final_answer(r"\boxed{\frac{\sqrt{3}}{2}}") == r"\frac{\sqrt{3}}{2}"
    assert answers_equal(r"\frac{\sqrt{3}}{2}", r"\sqrt{3}/2")
    assert answers_equal(r"\frac{1}{2}", "0.5")
    assert not answers_equal("x+1", "x-1")
    assert not answers_equal("2m", "2")
    assert not answers_equal("", "")


def test_grade_regions():
    raw = "Natalia sold 48/2 = 24 clips.\n#### 72"
    assert grade("72", extract_reference_answer(raw), "gsm8k", False) == ("72", "correct")
    assert grade("not known", "72", "gsm8k", False)[1] == "parse_failed"
    assert grade(r"\boxed{72", "72", "gsm8k", False)[1] == "parse_failed"
    assert grade(r"\boxed{72}", "72", "gsm8k", True)[1] == "truncated"
    for p, r in [("-1,234.5 kg", "-1234.5"), (r"25\%", ".25"), ("$72.00", "72")]:
        assert grade(p, r, "gsm8k", False)[1] == "correct"


@pytest.mark.parametrize(("text", "expected"), [
    (r"\boxed{12\text{ students}}", "12"),
    (r"\boxed{42\text{ marbles}}", "42"),
    (r"\boxed{1\,200}", "1200"),
    (r"\boxed{\$1,\!350}", "1350"),
    (r"\boxed{1,\!234,\!567.50}", "1234567.50"),
    (r"\boxed{40\ \text{minutes}}", "40"),
    (r"\boxed{800\ \text{words}}", "800"),
    (r"\boxed{22.5\ \mathrm{hours}}", "22.5"),
    (r"1\,234\,567.50 tickets", "1234567.5"),
    ("18 children", "18"),
    ("12 notebooks", "12"),
    ("1 student", "1"),
])
def test_gsm_count_units_and_thousands(text, expected):
    assert grade(text, expected, "gsm8k", False)[1] == "correct"
    assert grade(text, "999", "gsm8k", False)[1] == "incorrect"
    assert answers_equal(text, expected, dataset="gsm8k")


@pytest.mark.parametrize("text", [
    r"12\text{ students} + 3", "12 students and 4 teachers", "12 x", "12x", "12m",
    r"12\text{ x}", "12 minus", "12 apples^2", "12 apples2", "12 + 0", "12 000", r"1\,2",
    "1 million", "12 thousands", "1 xyz", "12m^2", "1 squared", "1 alpha", "1 divided", "1 half",
    r"1,\!23", r"1\!200", r"12\ 000", r"12\ \text{x}", r"12\ \text{words} + 3",
    r"12,\!345\ \text{words} and 6", "** The team finished in 223 seconds",
])
def test_gsm_does_not_discard_extra_terms_or_variables(text):
    assert grade(text, "12", "gsm8k", False)[1] == "parse_failed"


def test_math_does_not_use_gsm_count_heuristic():
    for text in (r"\boxed{12\text{ students}}", "12 marbles", "12m", "12+x"):
        assert grade(text, "12", "math500", False)[1] != "correct"
