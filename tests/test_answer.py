from early_exit.answer import answers_equal, extract_final_answer, extract_reference_answer


def test_extract_boxed_and_gsm_marker():
    assert extract_final_answer("work then \\boxed{42}") == "42"
    assert extract_reference_answer("steps\n#### 1,200") == "1,200"


def test_numeric_fraction_percent():
    assert answers_equal("1/2", "0.5")
    assert answers_equal("50%", "0.5")
    assert answers_equal("$1,200", "1200")
