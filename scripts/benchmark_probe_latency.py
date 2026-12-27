#!/usr/bin/env python3
"""Small probe-check latency benchmark.

The reuse path reads the cached FP16 hidden states.  The re-encode path uses
the same frozen model and probe, but forwards each original prefix again.  It
is intentionally a microbenchmark, rather than an online decoding loop.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from early_exit.config import ExperimentConfig
from early_exit.io import read_json, read_jsonl
from early_exit.modeling import extract_batch_features, load_causal_lm
from early_exit.probes import load_probe


def _sync(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _candidate_records(rows, limit):
    records = []
    for row in rows:
        generated = row["generated_token_ids"]
        for index, candidate in enumerate(row.get("candidates", [])):
            token_index = int(candidate["token_index"])
            if token_index < 1 or token_index > len(generated):
                raise ValueError(f"Candidate outside generated prefix for {row['question_id']}")
            records.append((row, index, token_index))
            if len(records) >= limit:
                return records
    return records


def _vectors(records, probe_state, base_dir):
    feature, depth = probe_state["feature"], probe_state.get("depth", "1.00")
    outputs, candidates = [], 0
    depth_index = {"0.25": 0, "0.50": 1, "0.75": 2, "1.00": 3}
    for row, index, token_index in records:
        tensor_path = base_dir / row["hidden_state_cache_file"]
        payload = torch.load(tensor_path, map_location="cpu", weights_only=True)
        hidden = payload["hidden_states"].numpy()
        if len(row.get("candidate_features", [])) != len(row["candidates"]):
            raise ValueError(f"Candidate feature mismatch for {row['question_id']}")
        item = row["candidate_features"][index]
        candidates += 1
        if feature == "length":
            outputs.append([float(token_index)])
        elif feature == "entropy":
            outputs.append([float(item["entropy"])])
        else:
            value = hidden[index].reshape(-1) if depth == "all" else hidden[index, depth_index[depth]]
            outputs.append(value.astype(np.float32))
    return outputs, candidates


def _reencode_inputs(records):
    batch = []
    for row, _, token_index in records:
        prompt = row["prompt_token_ids"]
        generated = row["generated_token_ids"][:token_index]
        ids = prompt + generated
        batch.append((ids, [len(ids) - 1]))
    return batch


def _probe_vectors(encoded, probe_state):
    feature = probe_state["feature"]
    depth = probe_state.get("depth", "1.00")
    depth_index = {"0.25": 0, "0.50": 1, "0.75": 2, "1.00": 3}
    vectors = []
    entropies = []
    for hidden, entropy in encoded:
        vectors.extend(hidden)
        entropies.extend(entropy)
    if feature in ("linear", "mlp"):
        return [v.reshape(-1).numpy() if depth == "all" else v[depth_index[depth]].numpy()
                for v in vectors]
    if feature == "entropy":
        return [[float(x)] for x in entropies]
    # Length is supplied by the caller because it is not a model output.
    return None


def benchmark(rows, probe_state, base_dir, iterations, device, cfg_path=None,
              max_candidates=30, batch_size=1, warmup=1):
    if max_candidates < 1 or batch_size < 1 or warmup < 0:
        raise ValueError("max_candidates, batch_size and warmup must be non-negative/positive")
    probe = load_probe(probe_state["state"])
    records = _candidate_records(rows, max_candidates)
    reuse_x, candidate_count = _vectors(records, probe_state, base_dir)
    if not reuse_x:
        raise ValueError("No candidates selected")
    reuse_scores = np.asarray(probe.predict_proba(reuse_x), dtype=np.float64)
    _sync(device)
    for _ in range(warmup):
        probe.predict_proba(reuse_x)
    _sync(device)
    start = time.perf_counter()
    for _ in range(iterations):
        probe.predict_proba(reuse_x)
    _sync(device)
    reuse_ms = (time.perf_counter() - start) * 1000 / iterations

    cfg = ExperimentConfig.load(cfg_path).generation if cfg_path else ExperimentConfig().generation
    cfg.device_map = {"": device} if str(device).startswith("cuda") else device
    _, model = load_causal_lm(cfg)
    inputs = _reencode_inputs(records)
    reencode_scores = None
    def run_reencode():
        nonlocal reencode_scores
        encoded = []
        for start_index in range(0, len(inputs), batch_size):
            encoded.extend(extract_batch_features(model, inputs[start_index:start_index + batch_size]))
        vectors = _probe_vectors(encoded, probe_state)
        if vectors is None:
            vectors = [[float(token_index)] for _, _, token_index in records]
        reencode_scores = np.asarray(probe.predict_proba(vectors), dtype=np.float64)
    _sync(device)
    for _ in range(warmup):
        run_reencode()
    _sync(device)
    start = time.perf_counter()
    for _ in range(iterations):
        run_reencode()
    _sync(device)
    reencode_ms = (time.perf_counter() - start) * 1000 / iterations
    if not np.allclose(reuse_scores, reencode_scores, rtol=1e-4, atol=1e-5):
        raise ValueError("Reuse and re-encode probe probabilities differ")
    prefix_tokens = sum(len(ids) for ids, _ in inputs)
    batch_count = (len(inputs) + batch_size - 1) // batch_size
    return {
        "reuse_latency_ms": reuse_ms,
        "reencode_latency_ms": reencode_ms,
        "extra_latency_ms": reencode_ms - reuse_ms,
        "reuse_forward_count": 0,
        "reencode_forward_count": iterations * batch_count,
        "warmup_forward_count": warmup * batch_count,
        "measured_reencode_forward_count": iterations * batch_count,
        "warmup_iterations": warmup,
        "candidate_count": candidate_count,
        "reuse_forward_tokens": 0,
        "reencode_forward_tokens": iterations * prefix_tokens,
        "extra_processing_tokens": iterations * prefix_tokens,
        "prefix_tokens_per_candidate": prefix_tokens / candidate_count,
        "reencode_forward_tokens_per_candidate": iterations * prefix_tokens / candidate_count,
        "extra_processing_tokens_per_candidate": iterations * prefix_tokens / candidate_count,
        "reuse_average_latency_ms_per_candidate": reuse_ms / candidate_count,
        "reencode_average_latency_ms_per_candidate": reencode_ms / candidate_count,
        "device": str(device),
        "dtype": str(model.dtype),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--config")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-candidates", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args(argv)
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    rows = list(read_jsonl(args.rollouts))
    if not rows:
        raise ValueError("Empty rollout file")
    state = read_json(args.probe)
    result = benchmark(rows, state, Path(args.rollouts).parent, args.iterations, args.device, args.config,
                       args.max_candidates, args.batch_size, args.warmup)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()

