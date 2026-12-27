import pytest
import torch

from early_exit.probes import LinearProbe
from scripts import benchmark_probe_latency as benchmark
from scripts.benchmark_probe_latency import _reencode_inputs, main
from early_exit.modeling import extract_batch_features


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
    from scripts.benchmark_probe_latency import _candidate_records
    records = _candidate_records(rows, 2)
    assert _reencode_inputs(records) == [([1, 2, 3], [2]), ([1, 2, 3, 4, 5, 6], [5])]


def test_benchmark_cpu_tiny_model_end_to_end(tmp_path, tok, tiny, monkeypatch):
    ids = [tok.bos_token_id, 3, 4]
    vectors, entropies = extract_batch_features(tiny, [(ids, [2])])[0]
    tensor_path = tmp_path / "hidden.pt"
    torch.save({"hidden_states": vectors}, tensor_path)
    probe = LinearProbe().fit(vectors[0].reshape(1, -1).numpy(), [1])
    probe_path = tmp_path / "probe.json"
    from early_exit.io import write_json
    write_json(probe_path, {"feature": "linear", "depth": "all", "state": probe.state_dict()})
    rows_path = tmp_path / "rows.jsonl"
    from early_exit.io import write_jsonl
    write_jsonl(rows_path, [{
        "question_id": "q", "prompt_token_ids": [tok.bos_token_id],
        "generated_token_ids": [3, 4, 5], "candidates": [{"candidate_id": 0, "token_index": 2}],
        "candidate_features": [{"candidate_id": 0, "entropy": entropies[0]}],
        "hidden_state_cache_file": "hidden.pt",
    }])
    monkeypatch.setattr(benchmark, "load_causal_lm", lambda cfg: (tok, tiny))
    result = benchmark.main(["--rollouts", str(rows_path), "--probe", str(probe_path),
                             "--device", "cpu", "--iterations", "1", "--warmup", "0",
                             "--batch-size", "1", "--max-candidates", "1"])
    assert result["candidate_count"] == 1
    assert result["measured_reencode_forward_count"] == 1
    assert result["reencode_forward_count"] == 1
    assert result["reencode_forward_tokens"] == 3
    assert "estimated_reuse_flops" not in result
