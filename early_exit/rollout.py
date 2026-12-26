"""Generate unpadded, token-exact full trajectories and batched forced exits."""
from dataclasses import asdict
from pathlib import Path
import torch
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

from .answer import extract_reference_answer, grade
from .candidates import find_candidates
from .config import ExperimentConfig
from .io import append_jsonl, checked_model_dtype, config_hash, pending_rows, read_jsonl, unique_rows, write_jsonl
from .modeling import load_causal_lm
from .prompting import build_prompt, forced_input


def _decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def trim_generated(ids, eos, limit):
    """Count the first EOS as generated, never count right padding."""
    stops = {eos} if isinstance(eos, int) else set(eos)
    for i, token in enumerate(ids):
        if token in stops:
            return ids[:i + 1], "eos"
    if len(ids) != limit:
        raise ValueError("Unrecognised generation stop without EOS or length limit")
    return ids, "max_new_tokens"


def first_complete_box_token_count(tok, token_ids):
    """Return the first token count that closes the injected ``\\boxed{``.

    The opening brace is supplied by ``forced_exit_suffix``.  Prefix decoding
    at every token keeps the check correct when a brace or a backslash is split
    across tokenizer boundaries.
    """
    for count in range(1, len(token_ids) + 1):
        text = _decode(tok, token_ids[:count])
        depth, escaped = 1, False
        for char in text:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return count
    return None


def answer_box_audit(tok, raw_token_ids, raw_termination_reason):
    """Trim a forced answer at its first complete box and retain raw metadata."""
    raw_ids = list(map(int, raw_token_ids))
    box_count = first_complete_box_token_count(tok, raw_ids)
    closed = box_count is not None
    effective_ids = raw_ids[:box_count] if closed else raw_ids
    return {
        "generated_token_ids": effective_ids,
        "generated_length": len(effective_ids),
        "raw_generated_token_ids": raw_ids,
        "raw_generated_length": len(raw_ids),
        "raw_termination_reason": raw_termination_reason,
        "answer_box_closed": closed,
        "answer_box_token_count": box_count,
        "effective_termination_reason": "answer_box" if closed else raw_termination_reason,
        "truncated": raw_termination_reason == "max_new_tokens" and not closed,
    }


class _AnswerBoxStoppingCriteria(StoppingCriteria):
    """Stop each forced sequence independently after its first closed box."""

    def __init__(self, tok, prompt_length):
        self.tok = tok
        self.prompt_length = prompt_length
        self.stop_lengths = {}

    def __call__(self, input_ids, scores, **kwargs):
        stopped = []
        for index, row in enumerate(input_ids):
            count = first_complete_box_token_count(self.tok, row[self.prompt_length:].tolist())
            stopped.append(count is not None)
            if count is not None:
                self.stop_lengths.setdefault(index, count)
        return torch.tensor(stopped, dtype=torch.bool, device=input_ids.device)


def _raw_generation_row(row, tok, eos, limit, forced, answer_box_stop_length=None):
    """Recover a raw stop reason from an online HF batch output.

    ``answer_box_stop_length`` comes from the stopping criterion. It is needed
    when PAD equals EOS, because a finished row can contain EOS-valued padding
    immediately after its answer box. Historical replay does not call this
    helper and instead trusts the cached raw termination fields.
    """
    ids = list(map(int, row))
    if forced and answer_box_stop_length is not None:
        if not 0 < answer_box_stop_length <= len(ids):
            raise ValueError("Invalid online answer-box stop length")
        return ids[:answer_box_stop_length], "answer_box"
    stops = {eos} if isinstance(eos, int) else set(eos)
    eos_at = next((i for i, token in enumerate(ids) if token in stops), None)
    box_at = first_complete_box_token_count(tok, ids) if forced else None
    if forced and box_at is not None and (eos_at is None or box_at < eos_at):
        return ids[:box_at], "answer_box"
    if eos_at is not None:
        return ids[:eos_at + 1], "eos"
    if len(ids) != limit:
        raise ValueError("Unrecognised generation stop without EOS, answer box, or length limit")
    return ids, "max_new_tokens"


@torch.inference_mode()
def _generate_batch(model, tok, prompts, cfg, forced=False, return_audit=False):
    g = cfg.generation
    limit = g.exit_max_new_tokens if forced else g.max_new_tokens
    width = max(map(len, prompts))
    pad = tok.pad_token_id
    inputs = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=model.device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=model.device)
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tok.eos_token_id
    sample = g.temperature > 0 and not forced
    # The published generation config enables sampling. Reset its warpers for greedy runs.
    options = dict(temperature=g.temperature, top_p=g.top_p, top_k=0) if sample else dict(temperature=1., top_p=1.)
    criterion = _AnswerBoxStoppingCriteria(tok, width) if forced else None
    stopping = StoppingCriteriaList([criterion]) if criterion else None
    kwargs = dict(input_ids=inputs, attention_mask=mask, do_sample=sample,
                  max_new_tokens=limit, pad_token_id=pad, eos_token_id=eos,
                  return_dict_in_generate=False, output_scores=False, **options)
    if stopping is not None:
        kwargs["stopping_criteria"] = stopping
    sequences = model.generate(**kwargs)
    results = []
    for index, row in enumerate(sequences[:, width:].cpu().tolist()):
        stop_length = criterion.stop_lengths.get(index) if criterion else None
        raw_ids, raw_reason = _raw_generation_row(row, tok, eos, limit, forced, stop_length)
        if forced:
            results.append(answer_box_audit(tok, raw_ids, raw_reason))
        else:
            results.append((raw_ids, raw_reason))
    if return_audit:
        return results
    return [(x["generated_token_ids"], x["raw_termination_reason"]) if forced else x for x in results]


def _assemble_rollout(item, prompt, ids, result, tok, cfg):
    generated, reason = result
    body = generated[:-1] if reason == "eos" else generated
    close = tok.encode("</think>", add_special_tokens=False)
    if len(close) != 1 or _decode(tok, close) != "</think>":
        raise ValueError("Expected the single DeepSeek </think> token")
    boundary = body.index(close[0]) if close[0] in body else len(body)
    reasoning = _decode(tok, body[:boundary])
    final_ids = body[boundary + 1:]
    final = _decode(tok, final_ids)
    raw = str(item["answer"])
    dataset = item.get("dataset", "gsm8k")
    reference = extract_reference_answer(raw if dataset.lower().startswith("gsm")
                                         else str(item.get("standard_answer", raw)))
    truncated = reason == "max_new_tokens"
    answer, status = grade(final, reference, dataset, truncated, cfg.answer_tolerance)
    candidates = find_candidates(reasoning, tok, token_ids=body[:boundary], **asdict(cfg.candidates))
    suffix_ids = tok.encode(cfg.forced_exit_suffix, add_special_tokens=False)
    if close[0] not in suffix_ids or tok.bos_token_id in suffix_ids:
        raise ValueError("Forced suffix must close thinking without a BOS")
    return {
        "question_id": str(item["question_id"]), "question": item["question"],
        "dataset": dataset, "split": item.get("split"), "exploratory": item.get("exploratory", False),
        "raw_reference": raw, "reference_answer": reference,
        "prompt": prompt, "prompt_token_ids": ids, "prompt_token_count": len(ids),
        "generated_token_ids": generated, "generated_length": len(generated),
        "raw_response": _decode(tok, body), "reasoning": reasoning, "final_segment": final,
        "reasoning_token_count": boundary, "final_answer_token_count": len(final_ids),
        "close_token_count": int(boundary < len(body)), "eos_token_count": int(reason == "eos"),
        "termination_reason": reason, "truncated": truncated, "full_status": status,
        "full_answer": answer, "full_correct": status == "correct",
        "full_short_applicable": boundary < len(body),
        "full_short_answer": None, "full_short_correct": None, "full_short_status": None,
        "full_short_generated_length": None,
        "forced_exit_suffix": cfg.forced_exit_suffix, "suffix_token_ids": suffix_ids,
        "suffix_token_count": len(suffix_ids), "candidates": [asdict(c) for c in candidates],
        "forced_answers": [], "fixed_answers": [], "fixed_budgets": cfg.fixed_budgets.copy(),
        "rollout_key": cfg.rollout_key(),
    }


def _force_batch(rows, model, tok, cfg):
    jobs = []
    for row in rows:
        natural = {c["token_index"]: c for c in row["candidates"]}
        end = row["reasoning_token_count"]
        budgets = {b for b in row["fixed_budgets"] if b <= end}
        short = {end} if row["full_short_applicable"] else set()
        for t in sorted(natural.keys() | budgets | short):
            jobs.append((row, t, natural.get(t), t in budgets, t in short))
    size = cfg.generation.forced_batch_size
    for offset in range(0, len(jobs), size):
        batch = jobs[offset:offset + size]
        contexts = [forced_input(row["prompt_token_ids"], row["generated_token_ids"], t,
                                 row["suffix_token_ids"]) for row, t, *_ in batch]
        results = _generate_batch(model, tok, contexts, cfg, forced=True, return_audit=True)
        for (row, t, candidate, fixed, short), audit in zip(batch, results, strict=True):
            ids = audit["generated_token_ids"]
            text = _decode(tok, ids)
            region = row["forced_exit_suffix"].split("</think>")[-1] + text
            truncated = audit["truncated"]
            answer, status = grade(region, row["reference_answer"], row["dataset"],
                                   truncated, cfg.answer_tolerance)
            result = dict(token_index=t, answer_text=text, answer=answer, status=status,
                          correct=status == "correct", suffix_token_count=row["suffix_token_count"],
                          termination_reason=audit["raw_termination_reason"], **audit)
            if candidate:
                row["forced_answers"].append({**result, "candidate_id": candidate["candidate_id"]})
            if fixed:
                row["fixed_answers"].append({**result, "budget": t})
            if short:
                for key in ("answer", "correct", "status", "generated_length", "generated_token_ids",
                            "answer_text", "termination_reason", "truncated", "raw_generated_token_ids",
                            "raw_generated_length", "raw_termination_reason", "answer_box_closed",
                            "answer_box_token_count", "effective_termination_reason"):
                    row[f"full_short_{key}"] = result[key]


def collect_jsonl(input_path, out_path, cfg: ExperimentConfig, limit=None, resume=True):
    from transformers import set_seed

    items = unique_rows(read_jsonl(input_path))
    if not items or Path(input_path).resolve() == Path(out_path).resolve():
        raise ValueError("Provide nonempty source data and a distinct rollout path")
    keys = {qid: config_hash([cfg.rollout_key(), item]) for qid, item in items.items()}
    pending, cached = pending_rows(items, out_path, keys, resume)
    cached_dtype = checked_model_dtype(cached.values())
    pending = pending[:limit]
    if not pending:
        return 0
    g = cfg.generation
    tok, model = load_causal_lm(g)
    if cached_dtype is not None and cached_dtype != str(model.dtype):
        raise ValueError(f"Cached model_dtype {cached_dtype} differs from loaded {model.dtype}. "
                         "Resume with the same precision or use a new output path.")
    if not resume:
        write_jsonl(out_path, [])
    cfg.save(str(out_path) + ".config.json")
    for start in range(0, len(pending), g.batch_size):
        batch = pending[start:start + g.batch_size]
        prompts = [build_prompt(item["question"], tok, cfg) for item in batch]
        if g.temperature > 0:
            # HF samples from a shared generator. Per-question seeds survive partial
            # batches and resuming a larger data subset from a smaller pilot.
            generated = []
            for item, (_, ids) in zip(batch, prompts, strict=True):
                set_seed((g.seed + int(config_hash(item["question_id"]), 16)) % 2**32)
                generated.extend(_generate_batch(model, tok, [ids], cfg))
        else:
            generated = _generate_batch(model, tok, [ids for _, ids in prompts], cfg)
        rows = [_assemble_rollout(item, prompt, ids, result, tok, cfg)
                for item, (prompt, ids), result in zip(batch, prompts, generated, strict=True)]
        _force_batch(rows, model, tok, cfg)
        for row in rows:
            row["cache_key"] = keys[row["question_id"]]
            row["model_dtype"] = str(model.dtype)
            append_jsonl(out_path, row)
    return len(pending)
