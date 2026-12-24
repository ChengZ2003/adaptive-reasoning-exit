"""Frozen Qwen-compatible causal LM and selected next-token distributions."""
import torch

from .config import DEPTHS


def load_causal_lm(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.revision, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = getattr(torch, cfg.dtype)
    if dtype == torch.bfloat16 and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, revision=cfg.revision,
                                                torch_dtype=dtype, device_map=cfg.device_map)
    return tok, model.eval().requires_grad_(False)


@torch.inference_mode()
def extract_forward_features(model, ids, positions):
    """Single unpadded row. Return [candidate, depth, hidden] and entropy in nats."""
    if not positions or min(positions) < 0 or max(positions) >= len(ids):
        raise ValueError("Missing or out-of-range feature positions")
    tokens = torch.tensor([ids], device=model.device)
    hidden = model.base_model(input_ids=tokens, output_hidden_states=True, use_cache=False,
                              return_dict=True).hidden_states
    layers = len(hidden) - 1
    depth_indices = [max(1, round(layers * float(depth))) for depth in DEPTHS]
    selected = torch.stack([hidden[i][0, positions] for i in depth_indices], dim=1)
    # Qwen2's base model includes the final norm. Only project selected positions.
    logits = model.get_output_embeddings()(hidden[-1][0, positions]).float()
    logp = logits.log_softmax(dim=-1)
    entropy = -(logp.exp() * logp).sum(-1)
    return selected.half().cpu(), entropy.cpu().tolist()
