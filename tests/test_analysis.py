import pytest

from early_exit.analysis import (align_predictions, choose_threshold, compare_policies, failure_cases,
                                 fixed_budget_choice, pilot_summary, replay_policy, write_failure_html)
from early_exit.metrics import summarize_policy


def question(qid="a", full=True, points=((100, True, 20),), length=1000):
    labels = [dict(candidate_id=i, token_index=t, correct=correct, generated_length=cost,
                   suffix_token_count=12, status="correct" if correct else "incorrect")
              for i, (t, correct, cost) in enumerate(points)]
    return dict(question_id=qid, full_correct=full, full_status="correct" if full else "incorrect",
                generated_length=length, reasoning_token_count=length - 5, truncated=False,
                forced_answers=labels, cache_key=qid,
                candidates=[dict(candidate_id=a["candidate_id"], token_index=a["token_index"]) for a in labels],
                fixed_answers=[dict(token_index=b, budget=b, generated_length=10, correct=True,
                                    suffix_token_count=12) for b in (256, 512, 1024) if b <= length - 5])


def records(row, scores, fold=0, threshold=0.5):
    return [dict(question_id=row["question_id"], token_index=a["token_index"], candidate_id=a["candidate_id"],
                 feature="linear", fold=fold, threshold=threshold, probability=p, cache_key=row["cache_key"])
            for a, p in zip(row["forced_answers"], scores, strict=True)]


def test_oracle_global_44_percent():
    rows = [question(), question("b", points=())]
    stats = pilot_summary(rows)
    assert stats["oracle_token_saving"] == pytest.approx(.44)
    assert stats["oracle"]["generated_tokens"] == 1120
    assert stats["oracle"]["processed_tokens"] == 1132
    assert stats["candidate_coverage"] == .5


def test_oracle_min_cost_and_full_incorrect_fallback():
    rows = [question(points=((100, True, 60), (120, True, 10))), question("b", False),
            question("c", points=((980, True, 40),)), question("d", points=((100, False, 20),))]
    assert pilot_summary(rows)["oracle"]["generated_tokens"] == 3130


def test_negative_saving_and_forced_answer_cost():
    row = question(points=((980, True, 60),))
    result = summarize_policy([row], "probe", {"a": row["forced_answers"][0]})
    assert result["token_reduction"] == pytest.approx(-.04)
    assert result["processed_token_reduction"] == pytest.approx(-.052)


def test_harmful_and_beneficial_include_no_exit_questions():
    rows = [question(points=((100, False, 20),)), question("b", points=()), question("c", False),
            question("d", False), question("e", False)]
    result = summarize_policy(rows, "probe", {r["question_id"]: r["forced_answers"][0]
                                             if r["question_id"] in ("a", "c") else None for r in rows})
    assert (result["harmful_exit_count"], result["full_correct_count"], result["harmful_exit_rate"]) == (1, 2, .5)
    assert (result["beneficial_exit_count"], result["full_incorrect_count"]) == (1, 3)
    assert result["beneficial_exit_rate"] == pytest.approx(1 / 3)


def test_threshold_and_html(tmp_path):
    rows = [dict(question_id="q1", token_index=10, label=0)]
    result = choose_threshold(rows, [.9], {"q1": True, "no-exit": True}, .5)
    assert result["harmful_exit_rate"] == .5 and result["coverage"] == .5
    assert choose_threshold(rows, [1.], {"q1": True}, 0)["threshold"] > 1
    out = tmp_path / "failure.html"
    write_failure_html([], out)
    assert "Failure Cases" in out.read_text()


def test_threshold_replays_first_candidate_per_question():
    rows = [dict(question_id="q1", token_index=20, label=1), dict(question_id="q1", token_index=10, label=0)]
    assert choose_threshold(rows, [.95, .90], {"q1": True}, 0)["threshold"] == .95


def test_compare_policies_uses_exact_budgets_and_named_probes():
    row = question()
    preds = records(row, [.9])
    out = compare_policies([row], {"linear": preds, "mlp": [dict(preds[0], feature="mlp")]})
    costs = {r["policy"]: r["generated_tokens"] for r in out}
    assert costs == {"full_reasoning": 1000, "fixed_256": 266, "fixed_512": 522,
                     "fixed_1024": 1000, "linear": 120, "mlp": 120}
    row["fixed_answers"].clear()
    with pytest.raises(ValueError):
        fixed_budget_choice(row, 256)


def test_id_join_uses_time_not_input_or_candidate_order():
    a = question(points=((200, True, 10), (100, False, 10)))
    b = question("b", points=((100, False, 10),))
    rows = [a, b, question("c", points=())]
    preds = records(a, [.9, .75], 0, .7) + records(b, [.75], 1, .8)
    assert compare_policies(rows, {"linear": preds}) == compare_policies(rows, {"linear": preds[::-1]})
    aligned = align_predictions(rows, preds[::-1])
    assert replay_policy(aligned["a"])["candidate_id"] == 1
    assert replay_policy(aligned["b"]) is None and replay_policy(aligned["c"]) is None
    assert len(failure_cases(rows, preds)) == 1
    assert len(failure_cases(rows, preds, .7)) == 2
    assert not failure_cases(rows, preds, .8)


@pytest.mark.parametrize("kind", ["duplicate", "missing", "extra", "offset", "fold", "threshold", "key", "nan"])
def test_bad_predictions_fail_closed(kind):
    row = question(points=((100, False, 2), (200, True, 2)))
    preds = records(row, [.5, .8])
    if kind == "duplicate":
        preds.append(preds[0])
    elif kind == "missing":
        preds.pop()
    else:
        preds[0].update(dict(extra=dict(candidate_id=8), offset=dict(token_index=9), fold=dict(fold=9),
                             threshold=dict(threshold=.6), key=dict(cache_key="bad"),
                             nan=dict(probability=float("nan")))[kind])
    with pytest.raises(ValueError):
        align_predictions([row], preds)
