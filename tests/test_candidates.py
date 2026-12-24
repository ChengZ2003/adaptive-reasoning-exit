from early_exit.candidates import find_candidates


def test_candidate_spacing_and_cap():
    text = "hmm " + ("word " * 100) + "wait " + ("word " * 100) + "therefore " + ("word " * 100) + "hmm"
    out = find_candidates(text, min_gap_tokens=96, max_candidates=3)
    assert len(out) <= 3
    assert all(out[i].token_index - out[i - 1].token_index >= 96 for i in range(1, len(out)))


def test_paragraph_boundary_is_candidate():
    out = find_candidates("First thought.\n\nSecond thought.", min_gap_tokens=0)
    assert any(x.kind == "paragraph" for x in out)
