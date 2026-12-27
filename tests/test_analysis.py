import pytest

from early_exit.analysis import (align_predictions, choose_threshold, compare_policies, failure_cases,
                                 fixed_budget_choice, natural_budget_choice, pilot_summary, replay_policy,
                                 replay_probe_budget, write_failure_html)
from early_exit.metrics import summarize_policy


def question(qid="a", full=True, points=((100, True, 20),), length=1000, budgets=(256, 512, 1024)):
    labels = [dict(candidate_id=i, token_index=t, correct=correct, generated_length=cost,
                   suffix_token_count=12, status="correct" if correct else "incorrect")
              for i, (t, correct, cost) in enumerate(points)]
    return dict(question_id=qid, dataset="gsm8k", full_correct=full, full_status="correct" if full else "incorrect",
                generated_length=length, reasoning_token_count=length - 5, truncated=False,
                full_short_applicable=True, full_short_generated_length=4, full_short_correct=full,
                full_short_status="correct" if full else "incorrect", suffix_token_count=12,
                fixed_budgets=list(budgets), close_token_count=1,
                forced_answers=labels, cache_key=qid,
                candidates=[dict(candidate_id=a["candidate_id"], token_index=a["token_index"]) for a in labels],
                fixed_answers=[dict(token_index=b, budget=b, generated_length=10, correct=True,
                                    suffix_token_count=12) for b in budgets if b <= length - 5])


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


def test_earliest_correct_thinking_saving_is_independent_of_oracle():
    # Earliest correct at 20 costs more than finishing. Oracle prefers the later 40.
    a = question("a", points=((40, True, 3), (20, True, 60), (10, False, 2)), length=65)
    b = question("b", full=False, points=((30, True, 4),), length=105)
    c = question("c", points=(), length=205)
    d = question("d", points=((10, False, 2),), length=45)
    c["dataset"] = d["dataset"] = "math500"
    stats = pilot_summary([a, b, c, d])
    assert stats["earliest_correct_thinking_saving"] == pytest.approx((40 + 70) / 400)
    assert stats["by_dataset"]["gsm8k"]["earliest_correct_thinking_saving"] == pytest.approx(110 / 160)
    assert stats["by_dataset"]["math500"]["earliest_correct_thinking_saving"] == 0
    assert stats["thinking_oracle_saving"] == pytest.approx({"full_native": 20 / 400, "full_short": 20 / 400})


def test_earliest_correct_thinking_saving_zero_denominator():
    assert pilot_summary([question(points=(), length=5)])["earliest_correct_thinking_saving"] is None


def test_replay_charges_and_grades_non_exits_against_each_baseline():
    a = question(points=((50, False, 6),), length=200, budgets=(50,))
    b = question("b", points=(), length=100, budgets=(50,))
    a.update(reasoning_token_count=150, full_short_correct=False, full_short_status="incorrect")
    b.update(reasoning_token_count=40, full_short_correct=False, full_short_status="parse_failed",
             fixed_answers=[])
    a["fixed_answers"][0].update(a["forced_answers"][0])
    native, short, fixed, probe = compare_policies([a, b], {"linear": records(a, [.9])})
    assert (native["thinking_tokens"], native["final_answer_tokens"], native["total_generated_tokens"]) == (190, 110, 300)
    assert short["total_generated_tokens"] == 198 and short["injected_suffix_tokens"] == 24
    assert short["accuracy_delta"] == -1 and short["exit_count"] == 0
    assert native["vs_full_short"]["accuracy_delta"] == 1
    for policy in (fixed, probe):
        x, y = policy["vs_full_native"], policy["vs_full_short"]
        assert x["thinking_tokens"] == y["thinking_tokens"] == 90
        assert (x["final_answer_tokens"], x["total_generated_tokens"], x["injected_suffix_tokens"]) == (66, 156, 12)
        assert (y["final_answer_tokens"], y["total_generated_tokens"], y["injected_suffix_tokens"]) == (10, 100, 24)
        assert x["accuracy"] == .5 and x["accuracy_delta"] == -.5
        assert y["accuracy"] == 0 and y["accuracy_delta"] == 0
        assert x["token_reduction"] == pytest.approx(1 - 156 / 300)
        assert y["token_reduction"] == pytest.approx(1 - 100 / 198)
        assert y["processed_token_reduction"] == pytest.approx(1 - 124 / 222)


def test_oracle_uses_each_baselines_correctness_and_cost():
    a = question(points=((20, True, 10),), length=200)
    b = question("b", full=False, points=((30, True, 4),), length=200)
    c = question("c", points=((90, True, 20),), length=200)
    a.update(reasoning_token_count=100, full_short_correct=False, full_short_status="incorrect")
    b.update(reasoning_token_count=100, full_short_correct=True, full_short_status="correct")
    c.update(reasoning_token_count=100)
    stats = pilot_summary([a, b, c])
    assert stats["thinking_oracle_saving"] == pytest.approx({"full_native": 90 / 300, "full_short": 70 / 300})
    assert stats["total_oracle_saving"] == pytest.approx({"full_native": 260 / 600, "full_short": 70 / 312})
    assert stats["oracle"]["exit_count"] == 2 and stats["oracle"]["vs_full_short"]["exit_count"] == 1
    assert stats["oracle"]["vs_full_short"]["accuracy_delta"] == 0


def test_unclosed_thinking_uses_native_fallback_and_stays_in_denominator():
    row = question("open", full=False, points=(), length=100)
    row.update(close_token_count=0, reasoning_token_count=100, truncated=True, full_status="truncated",
               full_short_applicable=False, full_short_correct=None, full_short_generated_length=None,
               full_short_status=None)
    stats = pilot_summary([row, question("closed", points=())])
    assert stats["full_short_applicable_rate"] == stats["full_short_not_applicable_rate"] == .5
    assert stats["full_short_status_counts"] == {"correct": 1}
    short = stats["full_short"]
    assert short["n"] == 2 and short["full_short_not_applicable_count"] == 1
    assert short["accuracy"] == .5 and short["total_generated_tokens"] == 1099
    assert short["injected_suffix_tokens"] == 12
    assert pilot_summary([row])["full_short_not_applicable_rate"] == 1


def test_pilot_distributions_use_time_order_and_per_dataset_budgets():
    rows = [question("a", points=((10, True, 4),), length=105, budgets=(64, 128)),
            question("b", points=((30, True, 4), (20, False, 4)), length=205, budgets=(64, 128)),
            question("c", points=((10, True, 4), (20, False, 4), (30, True, 4)), length=305, budgets=(128,)),
            question("d", points=((20, False, 4),), length=405, budgets=(128,)),
            question("e", points=(), length=505, budgets=(128,))]
    for row in rows[2:]:
        row["dataset"] = "math500"
    stats = pilot_summary(rows)
    assert stats["thinking_length_quantiles"] == {"p25": 200, "p50": 300, "p75": 400, "p90": 460}
    assert stats["candidate_count_distribution"] == {"0": 1, "1": 2, "2": 1, "3": 1}
    assert stats["first_correct_token_distribution"] == {"10": 2, "30": 1, "none": 2}
    assert stats["first_correct_rank_distribution"] == {"1": 2, "2": 1, "none": 2}
    assert stats["correctness_flip_counts"] == dict(always_correct=1, delayed_correct=1, correct_then_wrong=1,
                                                   always_wrong=1, no_candidates=1)
    gsm, math = (stats["by_dataset"][name] for name in ("gsm8k", "math500"))
    assert gsm["n"] == 2 and math["n"] == 3
    assert set(gsm["fixed_policies"]) == {"fixed_64", "fixed_128"}
    assert set(math["fixed_policies"]) == set(stats["fixed_policies"]) == {"fixed_128"}


def test_missing_full_short_cannot_silently_reuse_native():
    row = question()
    del row["full_short_applicable"]
    with pytest.raises(ValueError, match="Recollect"):
        pilot_summary([row])
    row["full_short_applicable"] = False
    with pytest.raises(ValueError, match="Inconsistent Full-Short"):
        pilot_summary([row])
    row.update(full_short_applicable=True, full_short_generated_length=None)
    with pytest.raises(ValueError, match="Inconsistent Full-Short"):
        pilot_summary([row])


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


def test_threshold_prefers_highest_equivalent_cutoff():
    row = dict(question_id="q", token_index=100, label=1)
    chosen = choose_threshold([row], [.93], {"q": True}, .05)
    assert chosen["threshold"] == .93 and chosen["coverage"] == 1


def test_threshold_prefers_less_harm_before_higher_cutoff():
    # Same coverage: .6 exits correctly before the later .99 mistake.
    rows = [dict(question_id="q", token_index=200, label=0), dict(question_id="q", token_index=100, label=1)]
    chosen = choose_threshold(rows, [.99, .6], {"q": True}, 1)
    assert chosen["threshold"] == .6 and chosen["harmful_exit_rate"] == 0
    # If the first answer is wrong, skipping it is preferable at equal coverage.
    rows[0]["label"], rows[1]["label"] = 1, 0
    assert choose_threshold(rows, [.99, .6], {"q": True}, 1)["threshold"] == .99


def test_threshold_prefers_feasible_coverage_before_harm():
    rows = [dict(question_id=q, token_index=100, label=y) for q, y in [("a", 0), ("b", 1)]]
    full = {"a": True, "b": True}
    assert choose_threshold(rows, [.4, .9], full, .5)["threshold"] == .4
    assert choose_threshold(rows, [.4, .9], full, .49)["threshold"] == .9


def test_compare_policies_uses_exact_budgets_and_named_probes():
    row = question()
    preds = records(row, [.9])
    out = compare_policies([row], {"linear": preds, "mlp": [dict(preds[0], feature="mlp")]})
    costs = {r["policy"]: r["generated_tokens"] for r in out}
    assert costs == {"full_native": 1000, "full_short": 999, "fixed_256": 266, "fixed_512": 522,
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


def test_harmful_breakdown_uses_first_exit_only_and_keeps_policy_metrics():
    rows, preds = [], []
    for qid, status, prob in [("low", "incorrect", .6), ("high", "incorrect", .9),
                              ("parse", "parse_failed", .98), ("cut", "truncated", .99),
                              ("both_wrong", "incorrect", .99)]:
        row = question(qid, full=qid != "both_wrong", points=((100, False, 20), (150, False, 5)))
        row["forced_answers"][0]["status"] = status
        rows.append(row)
        preds.extend(records(row, [prob, 1.]))
    rows.append(question("empty", points=()))
    policies = compare_policies(rows, {"linear": preds[::-1]})
    stats = policies[-1]
    assert stats["harmful_exit_count"] == 4 and stats["harmful_exit_rate"] == .8
    assert stats["valid_wrong_answer_count"] == 2
    assert stats["high_confidence_wrong_exit_count"] == 1
    assert stats["parse_failure_count"] == stats["truncation_count"] == 1
    assert stats["high_confidence_threshold"] == .90
    assert all(s["high_confidence_wrong_exit_count"] is None for s in policies[:-1])
    changed = compare_policies(rows, {"linear": preds}, high_confidence_threshold=.6)[-1]
    assert changed == {**stats, "high_confidence_wrong_exit_count": 2, "high_confidence_threshold": .6}
    override = compare_policies(rows, {"linear": preds}, threshold=.995)[-1]
    assert override["high_confidence_wrong_exit_count"] == 4
    assert override["parse_failure_count"] == override["truncation_count"] == 0


def test_fixed_exit_has_a_status_but_no_probe_confidence():
    row = question()
    row["fixed_answers"][0].update(correct=False, status="incorrect")
    fixed = next(s for s in compare_policies([row], {}) if s["policy"] == "fixed_256")
    assert fixed["harmful_exit_count"] == fixed["valid_wrong_answer_count"] == 1
    assert fixed["high_confidence_wrong_exit_count"] is None


@pytest.mark.parametrize("value", [-.01, 1.01, float("nan")])
def test_confidence_cutoff_must_be_a_probability(value, tmp_path):
    row = question()
    with pytest.raises(ValueError, match="High-confidence"):
        compare_policies([row], {"linear": records(row, [.9])}, high_confidence_threshold=value)
    with pytest.raises(ValueError, match="High-confidence"):
        write_failure_html([], tmp_path / "wrong.html", high_confidence_threshold=value)


def test_natural_budget_uses_first_observed_candidate_without_future_length():
    row = question(points=((3000, True, 4), (1664, False, 4), (100, True, 4)), length=5000)
    row["candidates"] = list(reversed(row["candidates"]))
    row["reasoning_token_count"] = 5000
    assert natural_budget_choice(row, 1664)["token_index"] == 1664
    row["reasoning_token_count"] = 100
    assert natural_budget_choice(row, 1664)["token_index"] == 1664
    assert natural_budget_choice(question(points=((100, True, 4),), length=200), 1664) is None


def test_compare_policies_adds_budget_variants():
    row = question(points=((100, True, 4), (1664, True, 4)), length=2000, budgets=(256,))
    preds = records(row, [.1, .1])
    names = [x["policy"] for x in compare_policies([row], {"linear": preds},
                                                     natural_budgets=[1664], probe_budgets=[1664])]
    assert "natural_1664" in names and "linear_budget_1664" in names


def test_probe_budget_is_first_time_order_trigger():
    row = question(points=((100, False, 4), (1664, True, 4), (2000, True, 4)), length=2200)
    pairs = list(zip(row["forced_answers"], records(row, [.1, .2, .9])))
    assert replay_probe_budget(pairs, 1664, .8)["token_index"] == 1664
    assert replay_probe_budget(pairs, 1664, .05)["token_index"] == 100
    assert replay_probe_budget(pairs[:1], 1664, .8) is None


def test_policy_breakdown_and_truncation_saving():
    good = question("good", points=((100, False, 4),), length=400)
    bad = question("bad", full=False, points=((100, True, 4),), length=400)
    bad["full_status"] = "incorrect"
    cut = question("cut", full=False, points=((100, True, 4),), length=400)
    cut.update(full_status="truncated", truncated=True)
    choices = {r["question_id"]: r["forced_answers"][0] for r in (good, bad, cut)}
    result = summarize_policy([good, bad, cut], "probe", choices)
    assert result["original_correct_early_wrong_count"] == 1
    assert result["original_valid_wrong_early_correct_count"] == 1
    assert result["original_truncated_early_correct_count"] == 1
    assert result["token_saving_by_truncation"]["vs_full_native"]["truncated"]["saved_tokens"] > 0


def test_grouped_saving_matches_top_level_and_baselines_are_zero():
    rows = [question("a", points=((100, True, 4),), length=400),
            question("b", points=(), length=200)]
    native = summarize_policy(rows, "full_native", {r["question_id"]: None for r in rows})
    short = summarize_policy(rows, "full_short", {r["question_id"]: None for r in rows})
    for result in (native, short):
        for baseline in ("vs_full_native", "vs_full_short"):
            groups = result["token_saving_by_truncation"][baseline]
            assert sum(g["used_tokens"] for g in groups.values()) == result[baseline]["total_generated_tokens"]
            expected_baseline = sum(r["generated_length"] if baseline == "vs_full_native"
                                    else (r["reasoning_token_count"] + r["full_short_generated_length"]
                                          if r["full_short_applicable"] else r["generated_length"])
                                    for r in rows)
            assert sum(g["baseline_tokens"] for g in groups.values()) == expected_baseline
            assert sum(g["saved_tokens"] for g in groups.values()) == (
                expected_baseline - result[baseline]["total_generated_tokens"]
            )
        assert result["vs_full_native"]["token_reduction"] == (0 if result["policy"] == "full_native" else
                                                                  result["vs_full_native"]["token_reduction"])
    assert native["vs_full_native"]["token_reduction"] == 0
    assert short["vs_full_short"]["token_reduction"] == 0
    assert all(g["saving"] in (0, None)
               for g in native["token_saving_by_truncation"]["vs_full_native"].values())
    assert all(g["saving"] in (0, None)
               for g in short["token_saving_by_truncation"]["vs_full_short"].values())
