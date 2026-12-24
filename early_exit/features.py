"""Decoupled hidden-state extraction over cached generation token IDs."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union, List, Dict
import time

from .io import append_jsonl, existing_ids, read_jsonl
from .modeling import extract_forward_features, load_causal_lm


def extract_row_features(row: dict[str, Any], tokenizer: Any, model: Any, binary_cache_dir: Optional[Union[str, Path]] = None) -> dict[str, Any]:
    """Add candidate hidden states to one cached rollout without regenerating text.

    ``prompt_token_ids`` and ``generated_token_ids`` are the IDs used by generation.
    If an old cache lacks the prompt IDs, tokenization is used as a compatibility
    fallback and the resulting row records that fact.
    """
    import torch

    prompt_ids = row.get("prompt_token_ids")
    fallback = prompt_ids is None
    if prompt_ids is None:
        encoded = tokenizer(row.get("prompt", ""), return_tensors="pt", padding=True)
        prompt_ids = encoded["input_ids"][0].detach().cpu().tolist()
    prompt_ids = [int(x) for x in (prompt_ids or [])]
    generated_ids = [int(x) for x in row.get("generated_token_ids", [])]
    # Preserve the tokenizer's dtype where possible. CPU fixture paths use int64.
    input_ids = torch.tensor([list(map(int, prompt_ids)) + generated_ids], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    prompt_count = len(prompt_ids)
    if not prompt_ids:
        raise ValueError(f"Rollout {row.get('question_id')} has no prompt token IDs")
    candidates = row.get("candidates", [])
    positions = [
        min(input_ids.shape[1] - 1, prompt_count + max(1, int(item.get("token_index", 1))) - 1)
        for item in candidates
    ]
    forward = extract_forward_features(
        model, input_ids, attention_mask,
        positions=positions + [input_ids.shape[1] - 1],
    )
    entropies = row.get("entropy", [])
    row = dict(row)
    row["prompt_token_ids"] = list(map(int, prompt_ids))
    row["prompt_token_count"] = prompt_count
    row["candidate_features"] = [
        {
            "candidate_id": int(item.get("candidate_id", i)),
            "absolute_position": int(position),
            "hidden_states": forward.position_hidden_states.get(str(position), {}) if forward.position_hidden_states else {},
            "entropy": float(entropies[max(0, min(len(entropies) - 1, int(item.get("token_index", 1)) - 1))]) if entropies else None,
        }
        for i, (item, position) in enumerate(zip(candidates, positions))
    ]
    row["feature_extraction_status"] = "complete"
    row["hidden_states"] = forward.hidden_states
    if binary_cache_dir is not None:
        # JSONL keeps a human-readable mirror. The actual feature cache is torch
        # float16 so large hidden vectors do not silently become float64 text.
        import torch
        cache_dir = Path(binary_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(row.get("question_id", "row")))
        cache_path = cache_dir / f"{safe_id}.pt"
        depth_keys = sorted({key for item in row["candidate_features"] for key in item.get("hidden_states", {})}, key=float)
        vectors = []
        for item in row["candidate_features"]:
            vectors.append([item.get("hidden_states", {}).get(key, []) for key in depth_keys])
        payload = {
            "question_id": str(row.get("question_id")),
            "candidate_ids": [int(item.get("candidate_id", i)) for i, item in enumerate(row["candidate_features"])],
            "depth_keys": depth_keys,
            "hidden_states": torch.tensor(vectors, dtype=torch.float16) if vectors and depth_keys else torch.empty((0, 0, 0), dtype=torch.float16),
        }
        torch.save(payload, cache_path)
        row["hidden_state_cache_file"] = str(cache_path)
        row["hidden_state_cache_dtype"] = "float16"
    row["hidden_state_dtype"] = "float16"
    row["feature_extraction_fallback_tokenization"] = fallback
    row["features_created_at"] = time.time()
    return row


def extract_features_jsonl(
    input_path: Union[str, Path],
    out_path: Union[str, Path],
    model_id: str,
    dtype: str = "float16",
    device_map: str = "auto",
    limit: Optional[int] = None,
    resume: bool = True,
) -> int:
    """Read generation-only JSONL and append feature-enriched rows to another file."""
    tokenizer, model = load_causal_lm(model_id, dtype, device_map)
    done = existing_ids(out_path) if resume else set()
    binary_cache_dir = Path(out_path).with_suffix("").with_name(Path(out_path).stem + "_hidden_states")
    count = 0
    for row in read_jsonl(input_path):
        qid = str(row.get("question_id"))
        if qid in done:
            continue
        append_jsonl(out_path, extract_row_features(row, tokenizer, model, binary_cache_dir=binary_cache_dir))
        done.add(qid)
        count += 1
        if limit is not None and count >= limit:
            break
    return count
