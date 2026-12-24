"""Full rollout, candidate exits and hidden-state cache collection."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional, Union, List, Dict
import time

from .answer import answers_equal, extract_final_answer, extract_reference_answer
from .candidates import find_candidates
from .config import ExperimentConfig
from .io import append_jsonl, existing_ids
from .modeling import load_causal_lm
from .prompting import build_forced_answer_prompt, build_prompt


def _generate(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> tuple[str, list[int], list[float], list[int]]:
    import torch
    encoded = tokenizer(prompt, return_tensors="pt", padding=True)
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    do_sample = temperature > 0
    kwargs: dict[str, Any] = {
        **encoded,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "top_p": top_p,
        "return_dict_in_generate": True,
        "output_scores": True,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        kwargs["temperature"] = temperature
    with torch.inference_mode():
        out = model.generate(**kwargs)
    prompt_len = encoded["input_ids"].shape[1]
    generated_ids = out.sequences[0, prompt_len:].detach().cpu().tolist()
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    entropies: list[float] = []
    if getattr(out, "scores", None):
        for logits in out.scores:
            probs = torch.softmax(logits[0].float(), dim=-1)
            entropies.append(float((-(probs * torch.log(probs.clamp_min(1e-12))).sum()).item()))
    prompt_ids = encoded["input_ids"][0].detach().cpu().tolist()
    return text, generated_ids, entropies, prompt_ids


def _generate_batch(model: Any, tokenizer: Any, prompts: list[str], max_new_tokens: int, temperature: float, top_p: float) -> list[tuple[str, list[int], list[float], list[int]]]:
    """Generate a left-padded batch and return one tuple per prompt.

    The generated suffix starts at the shared padded prompt width. Entropy is
    recorded per batch row at each decoding step, so later candidate extraction
    remains an online prefix operation.
    """
    import torch
    if not prompts:
        return []
    encoded = tokenizer(prompts, return_tensors="pt", padding=True)
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    do_sample = temperature > 0
    kwargs: dict[str, Any] = {
        **encoded,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "top_p": top_p,
        "return_dict_in_generate": True,
        "output_scores": True,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        kwargs["temperature"] = temperature
    with torch.inference_mode():
        out = model.generate(**kwargs)
    prompt_width = encoded["input_ids"].shape[1]
    batch_ids = out.sequences[:, prompt_width:].detach().cpu().tolist()
    batch_entropy = [[] for _ in prompts]
    for logits in getattr(out, "scores", []) or []:
        probs = torch.softmax(logits.float(), dim=-1)
        values = (-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)).detach().cpu().tolist()
        for i, value in enumerate(values):
            batch_entropy[i].append(float(value))
    prompt_id_rows = []
    for i in range(len(prompts)):
        ids_row = encoded["input_ids"][i].detach().cpu().tolist()
        mask = encoded.get("attention_mask")
        mask_row = mask[i].detach().cpu().tolist() if mask is not None else [1] * len(ids_row)
        prompt_id_rows.append([int(token_id) for token_id, keep in zip(ids_row, mask_row) if keep])
    return [
        (tokenizer.decode(ids, skip_special_tokens=True), ids, ent, prompt_id_rows[i])
        for i, (ids, ent) in enumerate(zip(batch_ids, batch_entropy))
    ]


def _forced_answer(model: Any, tokenizer: Any, question: str, prefix: str, cfg: ExperimentConfig) -> tuple[str, list[int]]:
    prompt = build_forced_answer_prompt(question, prefix)
    text, ids, _, _ = _generate(
        model, tokenizer, prompt,
        cfg.generation.exit_max_new_tokens,
        0.0,
        1.0,
    )
    return text, ids


def _assemble_rollout(
    question_id: str,
    question: str,
    reference_answer: str,
    prompt: str,
    reasoning: str,
    generated_ids: list[int],
    entropies: list[float],
    prompt_token_ids: list[int],
    tokenizer: Any,
    model: Any,
    cfg: ExperimentConfig,
    extract_features: bool = False,
) -> dict[str, Any]:
    candidates = find_candidates(
        reasoning, tokenizer,
        cues=cfg.candidates.cues,
        min_gap_tokens=cfg.candidates.min_gap_tokens,
        max_candidates=cfg.candidates.max_candidates,
        token_ids=generated_ids,
    )
    # Save the exact prompt IDs used by generation. Feature extraction can run in a
    # later process without regenerating or retokenizing the rollout.
    full_answer = extract_final_answer(reasoning)
    row: dict[str, Any] = {
        "question_id": str(question_id),
        "question": question,
        "reference_answer": extract_reference_answer(reference_answer),
        "answer_parser_version": "numeric-boxed-v1",
        "prompt": prompt,
        "reasoning": reasoning,
        "generated_token_ids": generated_ids,
        "prompt_token_ids": list(map(int, prompt_token_ids)),
        "generated_length": len(generated_ids),
        "prompt_token_count": len(prompt_token_ids),
        "entropy": entropies,
        "feature_extraction_status": "pending" if not extract_features else "complete",
        "full_answer": full_answer,
        "full_correct": answers_equal(full_answer, reference_answer, cfg.answer_tolerance),
        "truncated": len(generated_ids) >= cfg.generation.max_new_tokens,
        "candidates": [asdict(candidate) for candidate in candidates],
        "forced_answers": [],
        "created_at": time.time(),
        "config_version": cfg.version,
    }
    for candidate in candidates:
        prefix = reasoning[:candidate.char_end]
        forced_text, forced_ids = _forced_answer(model, tokenizer, question, prefix, cfg)
        forced_answer = extract_final_answer(forced_text)
        row["forced_answers"].append({
            **asdict(candidate),
            "answer_text": forced_text,
            "answer": forced_answer,
            "correct": answers_equal(forced_answer, reference_answer, cfg.answer_tolerance),
            "generated_token_ids": forced_ids,
        })
    if extract_features:
        from .features import extract_row_features
        row = extract_row_features(row, tokenizer, model)
    return row


def collect_rollout(
    question_id: str,
    question: str,
    reference_answer: str,
    tokenizer: Any,
    model: Any,
    cfg: ExperimentConfig,
    extract_features: bool = False,
) -> dict[str, Any]:
    prompt = build_prompt(question, tokenizer, cfg.prompt_style)
    reasoning, generated_ids, entropies, prompt_token_ids = _generate(
        model, tokenizer, prompt,
        cfg.generation.max_new_tokens,
        cfg.generation.temperature,
        cfg.generation.top_p,
    )
    return _assemble_rollout(
        question_id, question, reference_answer, prompt, reasoning,
        generated_ids, entropies, prompt_token_ids, tokenizer, model, cfg, extract_features,
    )


def collect_jsonl(
    input_path: Union[str, Path],
    out_path: Union[str, Path],
    cfg: ExperimentConfig,
    limit: Optional[int] = None,
    resume: bool = True,
    extract_features: bool = False,
    batch_size: int = 1,
) -> int:
    """Collect JSONL rows with optional left-padded full-generation batches."""
    from .io import read_jsonl
    tokenizer, model = load_causal_lm(cfg.generation.model_id, cfg.generation.dtype, cfg.generation.device_map)
    done = existing_ids(out_path) if resume else set()
    pending = []
    for index, item in enumerate(read_jsonl(input_path)):
        qid = str(item.get("question_id", item.get("id", index)))
        if qid not in done:
            pending.append((qid, str(item.get("question", item.get("problem", ""))), str(item.get("answer", item.get("reference_answer", "")))))
        if limit is not None and len(pending) >= limit:
            break
    count = 0
    batch_size = max(1, int(batch_size))
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset:offset + batch_size]
        prompts = [build_prompt(question, tokenizer, cfg.prompt_style) for _, question, _ in batch]
        generated = _generate_batch(
            model, tokenizer, prompts,
            cfg.generation.max_new_tokens,
            cfg.generation.temperature,
            cfg.generation.top_p,
        ) if len(batch) > 1 else [_generate(model, tokenizer, prompts[0], cfg.generation.max_new_tokens, cfg.generation.temperature, cfg.generation.top_p)]
        for (qid, question, reference), prompt, result in zip(batch, prompts, generated):
            reasoning, generated_ids, entropies, prompt_token_ids = result
            row = _assemble_rollout(qid, question, reference, prompt, reasoning, generated_ids, entropies, prompt_token_ids, tokenizer, model, cfg, extract_features)
            append_jsonl(out_path, row)
            done.add(qid)
            count += 1
    return count
