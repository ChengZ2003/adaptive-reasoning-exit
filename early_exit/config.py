"""Configuration objects for the adaptive early-exit experiments.

The dataclasses intentionally contain only JSON-serialisable values so every run can
write the exact configuration next to its cache.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
from typing import Any, Dict, Optional, Union, List


@dataclass
class GenerationConfig:
    model_id: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    max_new_tokens: int = 2048
    exit_max_new_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 0.95
    do_sample: Optional[bool] = None
    seed: int = 42
    dtype: str = "float16"
    device_map: str = "auto"
    batch_size: int = 1

    def resolved_do_sample(self) -> bool:
        return bool(self.temperature > 0) if self.do_sample is None else self.do_sample


@dataclass
class CandidateConfig:
    cues: list[str] = field(default_factory=lambda: [
        "hmm", "wait", "alternatively", "let's check", "let us check",
        "therefore", "thus", "so",
    ])
    min_gap_tokens: int = 96
    max_candidates: int = 5


@dataclass
class ProbeConfig:
    n_splits: int = 5
    inner_val_fraction: float = 0.2
    max_harmful_exit_rate: float = 0.05
    seed: int = 42
    epochs: int = 100
    learning_rate: float = 1e-3
    hidden_dim: int = 64


@dataclass
class ExperimentConfig:
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    prompt_style: str = "deepseek_r1_math"
    answer_tolerance: float = 1e-6
    version: str = "stage1-v1"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        return cls(
            generation=GenerationConfig(**data.get("generation", {})),
            candidates=CandidateConfig(**data.get("candidates", {})),
            probe=ProbeConfig(**data.get("probe", {})),
            prompt_style=data.get("prompt_style", "deepseek_r1_math"),
            answer_tolerance=data.get("answer_tolerance", 1e-6),
            version=data.get("version", "stage1-v1"),
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ExperimentConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
