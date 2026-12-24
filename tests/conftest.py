"""Offline byte-level tokenizer and an untrained CPU Qwen2 with scripted generation."""
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from early_exit.config import ExperimentConfig


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


@pytest.fixture
def tok():
    vocab = ["<s>", "</s>", "<think>", "</think>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({x: i for i, x in enumerate(vocab)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<s>", eos_token="</s>",
                                  pad_token="</s>", additional_special_tokens=["<think>", "</think>"])
    tok.chat_template = "{{bos_token}}{{messages[0]['content']}}<think>\n"
    return tok


@pytest.fixture
def cfg():
    cfg = ExperimentConfig()
    cfg.candidates.min_start_tokens = 1
    cfg.candidates.min_gap_tokens = 2
    cfg.candidates.earliest_tokens = []
    cfg.generation.batch_size = 3
    cfg.probe.epochs = 3
    cfg.probe.patience = 2
    return cfg


@pytest.fixture
def tiny(tok):
    torch.manual_seed(6)
    cfg = Qwen2Config(vocab_size=len(tok), num_hidden_layers=4, hidden_size=16,
                      num_attention_heads=2, num_key_value_heads=2, intermediate_size=32,
                      eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                      bos_token_id=tok.bos_token_id)
    return Qwen2ForCausalLM(cfg).eval()


@pytest.fixture
def scripted(tiny, tok, monkeypatch):
    tiny.calls = []

    def generate(input_ids, attention_mask, **kwargs):
        assert kwargs["output_scores"] is False
        prompts = [ids[mask.bool()].tolist() for ids, mask in zip(input_ids, attention_mask)]
        tiny.calls.append(prompts)
        results = []
        for prompt in prompts:
            text = tok.decode(prompt)
            if "</think>" in text:
                response = "72}" if "Hmm" in text else "71}"
            else:
                thought = "plain" if "no cues" in text else "中 Wait, 23 Hmm. "
                response = thought + r"</think> Wait, final \boxed{72}"
            results.append(tok.encode(response, add_special_tokens=False) + [tok.eos_token_id])
        width = min(kwargs["max_new_tokens"], max(map(len, results)))
        padded = [row[:width] + [tok.pad_token_id] * max(0, width - len(row)) for row in results]
        return torch.cat([input_ids, torch.tensor(padded)], dim=1)

    monkeypatch.setattr(tiny, "generate", generate)
    return tiny
