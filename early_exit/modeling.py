"""Frozen Qwen-compatible causal LM and selected next-token distributions."""
import torch

from .config import DEPTHS


def model_dtype(requested):
    dtype = getattr(torch, requested)
    if dtype != torch.bfloat16:
        return dtype
    if not torch.cuda.is_available():
        return torch.float32
    # T4 can emulate BF16, but only native support is useful for generation.
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def load_causal_lm(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.revision, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, revision=cfg.revision,
                                                torch_dtype=model_dtype(cfg.dtype), device_map=cfg.device_map)
    return tok, model.eval().requires_grad_(False)


def extract_forward_features(model, ids, positions):
    return extract_batch_features(model, [(ids, positions)])[0]


@torch.inference_mode()
def extract_batch_features(model, batch):
    """Right-pad for forward only, preserving each unpadded candidate offset."""
    if not batch:
        return []
    width = max(len(ids) for ids, _ in batch)
    pad = model.config.pad_token_id or 0
    tokens, mask, rows, cols = [], [], [], []
    for i, (ids, positions) in enumerate(batch):
        if not positions or min(positions) < 0 or max(positions) >= len(ids):
            raise ValueError("Missing or out-of-range feature positions")
        tokens.append(ids + [pad] * (width - len(ids)))
        mask.append([1] * len(ids) + [0] * (width - len(ids)))
        rows.extend([i] * len(positions))
        cols.extend(positions)
    hidden = model.base_model(input_ids=torch.tensor(tokens, device=model.device),
                              attention_mask=torch.tensor(mask, device=model.device),
                              output_hidden_states=True, use_cache=False,
                              return_dict=True).hidden_states
    layers = len(hidden) - 1
    depth_indices = [max(1, round(layers * float(depth))) for depth in DEPTHS]
    selected = torch.stack([hidden[i][rows, cols] for i in depth_indices], dim=1)
    # Qwen2's base model includes the final norm. Only project selected positions.
    logits = model.get_output_embeddings()(selected[:, -1]).float()
    logp = logits.log_softmax(dim=-1)
    entropy = -(logp.exp() * logp).sum(-1)
    counts = [len(positions) for _, positions in batch]
    vectors = selected.half().cpu().split(counts)
    entropies = entropy.cpu().split(counts)
    # Avoid saving the whole batch's backing storage in each per-question file.
    return [(x.clone(), h.tolist()) for x, h in zip(vectors, entropies, strict=True)]
