from copy import deepcopy

from early_exit.replay import replay_rows


def _row(tok, text, *, reference="72", short=False):
    ids = tok.encode(text, add_special_tokens=False)
    item = dict(
        candidate_id=0,
        token_index=4,
        answer_text=text,
        answer="",
        status="truncated",
        correct=False,
        generated_token_ids=ids,
        generated_length=len(ids),
        termination_reason="max_new_tokens",
        truncated=True,
        suffix_token_count=12,
    )
    row = dict(
        question_id="g0", dataset="gsm8k", reference_answer=reference,
        forced_exit_suffix="\n</think>\n\nTherefore, the final answer is \\boxed{",
        final_segment="72", generated_token_ids=[9, 10, 11], generated_length=3,
        truncated=False, full_answer="wrong native answer", full_status="incorrect", full_correct=False,
        forced_answers=[item], fixed_answers=[], full_short_applicable=short,
    )
    if short:
        row.update(
            full_short_generated_token_ids=ids,
            full_short_generated_length=len(ids),
            full_short_termination_reason="max_new_tokens",
            full_short_answer_text=text,
            full_short_answer="", full_short_status="truncated", full_short_correct=False,
        )
    return row


def test_replay_closes_answer_box_without_mutating_source(tok):
    original = _row(tok, "72} extra")
    before = deepcopy(original)
    [row] = replay_rows([original], tok)
    assert original == before
    answer = row["forced_answers"][0]
    assert answer["answer"] == "72" and answer["status"] == "correct"
    assert answer["generated_length"] < answer["raw_generated_length"]
    assert answer["raw_termination_reason"] == "max_new_tokens"
    assert answer["effective_termination_reason"] == "answer_box"
    assert not answer["truncated"]
    assert row["full_answer"] == "72"
    assert row["full_status"] == "correct"
    assert row["full_correct"]
    assert row["generated_token_ids"] == [9, 10, 11] and row["generated_length"] == 3


def test_replay_updates_full_short_with_same_audit_fields(tok):
    source = _row(tok, "72} trailing", short=True)
    [row] = replay_rows([source], tok)
    [replayed_again] = replay_rows([row], tok)
    assert row["full_short_answer"] == "72"
    assert row["full_short_status"] == "correct"
    assert row["full_short_correct"]
    assert row["full_short_answer_box_closed"]
    assert row["full_short_raw_termination_reason"] == "max_new_tokens"
    assert replayed_again["full_short_raw_generated_token_ids"] == row["full_short_raw_generated_token_ids"]
    assert replayed_again["full_short_raw_generated_length"] == row["full_short_raw_generated_length"]
    assert replayed_again["full_short_raw_termination_reason"] == row["full_short_raw_termination_reason"]
