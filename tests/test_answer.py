from early_exit.answer import answers_equal, extract_final_answer, extract_reference_answer


def test_extract_boxed_and_gsm_marker():
    assert extract_final_answer("work then \\boxed{42}") == "42"
    assert extract_reference_answer("steps\n#### 1,200") == "1,200"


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
    from early_exit.answer import grade
    raw = "Natalia sold 48/2 = 24 clips.\n#### 72"
    assert grade("72", extract_reference_answer(raw), "gsm8k", False) == ("72", "correct")
    assert grade("not known", "72", "gsm8k", False)[1] == "parse_failed"
    assert grade(r"\boxed{72", "72", "gsm8k", False)[1] == "parse_failed"
    assert grade(r"\boxed{72}", "72", "gsm8k", True)[1] == "truncated"
    for p, r in [("-1,234.5 kg", "-1234.5"), (r"25\%", ".25"), ("$72.00", "72")]:
        assert grade(p, r, "gsm8k", False)[1] == "correct"
