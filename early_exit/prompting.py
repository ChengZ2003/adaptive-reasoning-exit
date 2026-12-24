"""Prompt construction kept separate from generation for reproducibility."""
from __future__ import annotations
from typing import Any


def build_prompt(question: str, tokenizer: Any = None, style: str = "deepseek_r1_math") -> str:
    user = (
        "Solve the following problem carefully. Think step by step, then provide the final answer.\n\n"
        f"Problem: {question}\n\nAnswer:"
    )
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            messages = [{"role": "user", "content": user}]
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return user


def build_forced_answer_prompt(question: str, reasoning_prefix: str) -> str:
    return (
        "Solve the problem below. The text after <reasoning_prefix> is a partial private reasoning trace. "
        "Do not continue the reasoning. Give only the final answer, with no explanation.\n\n"
        f"Problem: {question}\n\n<reasoning_prefix>\n{reasoning_prefix}\n</reasoning_prefix>\n\nFinal answer:"
    )
