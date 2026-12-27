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


def _vectors(rows, probe_state, base_dir):
    feature, depth = probe_state["feature"], probe_state.get("depth", "1.00")
    outputs, candidates = [], 0
    depth_index = {"0.25": 0, "0.50": 1, "0.75": 2, "1.00": 3}
    valid_rows = [row for row in rows if row.get("candidates")]
    for row in valid_rows:
        if not row.get("candidates"):
            continue
        tensor_path = base_dir / row["hidden_state_cache_file"]
        payload = torch.load(tensor_path, map_location="cpu", weights_only=True)
        hidden = payload["hidden_states"].numpy()
        if len(row.get("candidate_features", [])) != len(row["candidates"]):
            raise ValueError(f"Candidate feature mismatch for {row['question_id']}")
        for index, item in enumerate(row.get("candidate_features", [])):
            candidates += 1
            if feature == "length":
                outputs.append([float(row["candidates"][index]["token_index"])])
            elif feature == "entropy":
                outputs.append([float(item["entropy"])])
            else:
                value = hidden[index].reshape(-1) if depth == "all" else hidden[index, depth_index[depth]]
                outputs.append(value.astype(np.float32))
    return outputs, candidates


def _reencode_inputs(rows):
    batch = []
    for row in rows:
        prompt = row["prompt_token_ids"]
        generated = row["generated_token_ids"]
        ids = prompt + generated
        positions = [len(prompt) + c["token_index"] - 1 for c in row["candidates"]]
        if positions:
            batch.append((ids, positions))
    return batch


def benchmark(rows, probe_state, base_dir, iterations, device, cfg_path=None):
    probe = load_probe(probe_state["state"])
    reuse_x, candidate_count = _vectors(rows, probe_state, base_dir)
    _sync(device)
    start = time.perf_counter()
    for _ in range(iterations):
        probe.predict_proba(reuse_x)
    _sync(device)
    reuse_ms = (time.perf_counter() - start) * 1000 / iterations

    cfg = ExperimentConfig.load(cfg_path).generation if cfg_path else ExperimentConfig().generation
    cfg.device_map = {"": device} if str(device).startswith("cuda") else device
    tokenizer, model = load_causal_lm(cfg)
    inputs = _reencode_inputs(rows)
    _sync(device)
    start = time.perf_counter()
    for _ in range(iterations):
        encoded = extract_batch_features(model, inputs)
        flat = []
        for (vectors, entropies), row in zip(encoded, [r for r in rows if r.get("candidates")], strict=True):
            for index, vector in enumerate(vectors):
                if probe_state["feature"] in ("linear", "mlp"):
                    depth = probe_state.get("depth", "1.00")
                    depth_index = {"0.25": 0, "0.50": 1, "0.75": 2, "1.00": 3}
                    flat.append(vector.reshape(-1).numpy() if depth == "all"
                                else vector[depth_index[depth]].numpy())
                elif probe_state["feature"] == "length":
                    flat.append([float(row["candidates"][index]["token_index"])])
                else:
                    flat.append([float(entropies[index])])
        probe.predict_proba(flat)
    _sync(device)
    reencode_ms = (time.perf_counter() - start) * 1000 / iterations
    hidden_width = int(reuse_x[0].shape[-1]) if reuse_x and hasattr(reuse_x[0], "shape") else 1
    return {
        "reuse_latency_ms": reuse_ms,
        "reencode_latency_ms": reencode_ms,
        "extra_latency_ms": reencode_ms - reuse_ms,
        "reuse_forward_count": 0,
        "reencode_forward_count": len(inputs),
        "candidate_count": candidate_count,
        "estimated_reuse_flops": candidate_count * hidden_width * 2,
        "estimated_reencode_flops": sum(len(ids) for ids, _ in inputs) * hidden_width * 2,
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
    args = parser.parse_args(argv)
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    rows = list(read_jsonl(args.rollouts))
    if not rows:
        raise ValueError("Empty rollout file")
    state = read_json(args.probe)
    result = benchmark(rows, state, Path(args.rollouts).parent, args.iterations, args.device, args.config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()

