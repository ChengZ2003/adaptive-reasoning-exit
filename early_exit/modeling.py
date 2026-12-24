"""Optional Transformers/PyTorch integration.

Imports are lazy so candidate extraction, grading and fixture tests run on a plain
Python installation.  A clear error is raised only when a real model is requested.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Union, List, Dict
import math


class MissingMLDependencies(RuntimeError):
    """Raised when a command requiring torch/transformers is run without them."""


def require_ml_dependencies() -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise MissingMLDependencies(
            "This command requires torch and transformers. Install requirements.txt "
            "in Colab or a CUDA environment. Fixture tests do not require them."
        ) from exc
    return torch, AutoTokenizer, AutoModelForCausalLM


def load_causal_lm(model_id: str, dtype: str = "float16", device_map: str = "auto") -> tuple[Any, Any]:
    torch, AutoTokenizer, AutoModelForCausalLM = require_ml_dependencies()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) and hasattr(torch, dtype) else dtype
    kwargs = {"trust_remote_code": True, "device_map": device_map}
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tokenizer, model


def _model_device(model: Any) -> Any:
    try:
        return next(model.parameters()).device
    except Exception:
        return None


def _normalise_ids(ids: Any) -> Any:
    # input IDs from transformers can be list[int], list[list[int]], or a tensor.
    if hasattr(ids, "ndim") and ids.ndim == 1:
        return ids.unsqueeze(0)
    if isinstance(ids, list) and (not ids or isinstance(ids[0], int)):
        return [ids]
    return ids


def sequence_entropy(logits: Any) -> list[float]:
    """Return next-token entropy for each position, with no future-token access."""
    torch, _, _ = require_ml_dependencies()
    # logits[:, t, :] predicts token t+1.  The final position has no observed target.
    probs = torch.softmax(logits.float(), dim=-1)
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
    return entropy.detach().cpu().tolist()


def select_depth_indices(num_layers: int, fractions: Iterable[float] = (0.25, 0.5, 0.75, 1.0)) -> list[int]:
    if num_layers <= 0:
        return []
    # Hidden_states includes the embedding output at index 0.  Model layer L is L+1.
    # hidden_states[0] is embeddings, so layer index 1 corresponds to layer 1.
    # De-duplicate rounded depths for very small fixture models while retaining
    # exactly four requested outputs under normal DeepSeek layer counts.
    return [min(num_layers, max(1, int(round(num_layers * f)))) for f in fractions]


@dataclass
class ForwardFeatures:
    # ``hidden_states`` is retained as the final-position view for convenience.
    # ``position_hidden_states`` contains the same four depth vectors at every
    # requested absolute token position.
    hidden_states: dict[str, list[float]]
    entropy: list[float]
    generated_length: int
    position_hidden_states: Optional[Dict[str, Dict[str, List[float]]]] = None


def extract_forward_features(
    model: Any,
    input_ids: Any,
    attention_mask: Optional[Any] = None,
    depth_fractions: Iterable[float] = (0.25, 0.5, 0.75, 1.0),
    positions: Optional[Iterable[int]] = None,
) -> ForwardFeatures:
    """One forward pass on original token IDs.

    The returned vectors are the final non-padding token representation at four
    relative network depths.  Keeping the full input IDs here prevents retokenising
    generated text and makes padding alignment explicit.
    """
    torch, _, _ = require_ml_dependencies()
    input_ids = _normalise_ids(input_ids)
    # Accept a plain list in tiny mocks while keeping the real path tensor-native.
    if isinstance(input_ids, list):
        input_ids = torch.tensor(input_ids, dtype=torch.long)
    device = _model_device(model)
    if device is not None and hasattr(input_ids, "to"):
        input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
    hs = outputs.hidden_states
    num_layers = len(hs) - 1
    layer_indices = select_depth_indices(num_layers, depth_fractions)
    if attention_mask is not None:
        # Left padding means the last non-padding token is at sum(mask)-1 only
        # when the row starts at index zero. Compute the actual rightmost 1.
        positions_mask = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0).expand_as(attention_mask)
        last = (positions_mask * attention_mask.long()).max(dim=-1).values
    else:
        last = torch.full((input_ids.shape[0],), input_ids.shape[1] - 1, dtype=torch.long, device=input_ids.device)
    requested = [int(p) for p in (positions if positions is not None else [int(last[0].item())])]
    requested = [max(0, min(int(input_ids.shape[1]) - 1, p)) for p in requested]
    position_vectors: dict[str, dict[str, list[float]]] = {}
    for position in requested:
        vectors: dict[str, list[float]] = {}
        for fraction, layer_idx in zip(depth_fractions, layer_indices):
            tensor = hs[layer_idx]
            # This function is currently called on one rollout at a time.
            vec = tensor[0, position, :].detach().to(dtype=torch.float16).cpu().tolist()
            vectors[f"{float(fraction):.2f}"] = vec
        position_vectors[str(position)] = vectors
    # Keep entropy aligned to observed sequence positions. The final logit predicts
    # the next token, so it is useful as an online feature but is never interpreted
    # as a label or as access to future generated tokens.
    entropy_rows = sequence_entropy(outputs.logits)
    # This extractor is currently invoked one rollout at a time. Keep the full
    # batch shape in mind so callers never accidentally mix rows.
    entropies = entropy_rows[0] if entropy_rows else []
    final_vectors = position_vectors[str(requested[-1])] if requested else {}
    return ForwardFeatures(final_vectors, entropies, int(input_ids.shape[1]), position_vectors)


def hidden_feature_vector(hidden_states: dict[str, Any], entropy: Optional[float] = None) -> list[float]:
    """Flatten depth-wise hidden states and optionally append a scalar entropy."""
    result: list[float] = []
    for key in sorted(hidden_states, key=float):
        value = hidden_states[key]
        if hasattr(value, "detach"):
            value = value.detach().float().cpu().tolist()
        result.extend(float(x) for x in value)
    if entropy is not None:
        result.append(float(entropy))
    return result
