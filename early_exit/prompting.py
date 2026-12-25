"""A single chat turn. Never re-encode generated reasoning."""
from .config import ExperimentConfig


def build_prompt(question, tokenizer, cfg: ExperimentConfig):
    if "{question}" not in cfg.prompt:
        raise ValueError("Prompt must include {question}")
    messages = [{"role": "user", "content": cfg.prompt.replace("{question}", question)}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if not rendered.rstrip().endswith("<think>"):
        raise ValueError("Expected a DeepSeek-R1 generation template ending in <think>")
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if ids[:2] == [tokenizer.bos_token_id] * 2:
        raise ValueError("Duplicate BOS in rendered prompt")
    return rendered, ids


def forced_input(prompt_ids, generated_ids, token_index, suffix_ids):
    # Full-Short also applies when the very first generated token is </think>.
    if not 0 <= token_index <= len(generated_ids):
        raise ValueError("Checkpoint outside generated tokens")
    return prompt_ids + generated_ids[:token_index] + suffix_ids
