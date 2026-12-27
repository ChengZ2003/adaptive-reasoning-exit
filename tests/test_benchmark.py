import pytest

from scripts.benchmark_probe_latency import _reencode_inputs, main


def test_benchmark_help():
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_benchmark_reencode_uses_absolute_candidate_positions():
    rows = [{
        "prompt_token_ids": [1, 2],
        "generated_token_ids": [3, 4, 5, 6],
        "candidates": [{"token_index": 1}, {"token_index": 4}],
    }, {"prompt_token_ids": [7], "generated_token_ids": [8], "candidates": []}]
    assert _reencode_inputs(rows) == [([1, 2, 3, 4, 5, 6], [2, 5])]
