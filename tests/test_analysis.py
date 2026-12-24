from pathlib import Path
from early_exit.analysis import choose_threshold, compare_policies, write_failure_html


def test_threshold_and_html(tmp_path: Path):
    result = choose_threshold([0.9, 0.8, 0.1], [1, 0, 1], [1, 1, 1], max_harmful_exit_rate=0.5)
    assert 0 <= result["threshold"] <= 1
    out = tmp_path / "failure.html"
    write_failure_html([], out)
    assert "Failure Cases" in out.read_text()


def test_threshold_replays_first_candidate_per_question():
    result = choose_threshold(
        [0.9, 0.95, 0.7], [0, 1, 1], [1, 1, 1],
        max_harmful_exit_rate=0.0,
        question_ids=["q1", "q1", "q2"], candidate_ids=[0, 1, 0],
    )
    assert result["threshold"] >= 0.95


def test_compare_policies_accepts_nested_predictions():
    rollouts = [{
        "question_id": "q1", "generated_length": 100, "full_correct": True,
        "forced_answers": [{"candidate_id": 0, "token_index": 20, "correct": True}],
    }]
    out = compare_policies(rollouts, {"linear": {"q1": [0.9]}, "mlp": {"q1": [0.8]}}, 0.5)
    assert {row["policy"] for row in out} == {"full_reasoning", "fixed_budget", "linear", "mlp"}
