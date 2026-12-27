"""Versioned settings. Only rollout-affecting fields enter the collection key."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import json

from .io import config_hash, write_json

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
REVISION = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
DEPTHS = ("0.25", "0.50", "0.75", "1.00")
ROLLOUT_VERSION = "rollout-v4"
CUES = ("wait", "hmm", "alternatively", "let's check", "let us check", "double check", "double-check")


@dataclass
class GenerationConfig:
    model_id: str = MODEL_ID
    revision: str | None = REVISION
    max_new_tokens: int = 2048
    exit_max_new_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 0.95
    seed: int = 42
    dtype: str = "bfloat16"
    device_map: str = "auto"
    batch_size: int = 2
    forced_batch_size: int = 4

    def __post_init__(self):
        if self.model_id != MODEL_ID and self.revision == REVISION:
            self.revision = None
        if min(self.max_new_tokens, self.exit_max_new_tokens, self.batch_size, self.forced_batch_size) < 1:
            raise ValueError("Token limits and batch sizes must be positive")
        if self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("Invalid sampling configuration")


@dataclass
class CandidateConfig:
    cues: list[str] = field(default_factory=lambda: list(CUES))
    min_start_tokens: int = 96
    min_gap_tokens: int = 96
    max_candidates: int = 5
    earliest_tokens: list[int] = field(default_factory=lambda: [96, 224, 416, 704, 1088])


@dataclass
class ProbeConfig:
    n_splits: int = 5
    inner_val_fraction: float = 0.2
    max_harmful_exit_rate: float = 0.05
    seed: int = 42
    epochs: int = 60
    learning_rate: float = 1e-3
    hidden_dim: int = 32
    weight_decay: float = 1e-3
    batch_size: int = 64
    patience: int = 6
    c: float = 1.0
    depth: str = "1.00"

    @classmethod
    def formal_independent(cls):
        """Frozen development-to-independent-test probe settings."""
        return cls(depth="all", epochs=100, batch_size=32, patience=10,
                   max_harmful_exit_rate=0.1, hidden_dim=32, seed=42)


@dataclass
class ExperimentConfig:
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    fixed_budgets: list[int] = field(default_factory=lambda: [256, 512, 1024])
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    prompt: str = "Solve the problem step by step and put your final answer in \\boxed{}.\n\n{question}"
    forced_exit_suffix: str = "\n</think>\n\nTherefore, the final answer is \\boxed{"
    answer_tolerance: float = 1e-6
    version: str = ROLLOUT_VERSION

    def __post_init__(self):
        if self.version != ROLLOUT_VERSION:
            raise ValueError("Incompatible rollout version. Run init-config and recollect in a new directory.")
        if (not isinstance(self.fixed_budgets, list)
                or any(type(b) is not int or b < 1 for b in self.fixed_budgets)
                or len(set(self.fixed_budgets)) != len(self.fixed_budgets)):
            raise ValueError("fixed_budgets must be a list of distinct positive integers")

    @classmethod
    def pilot(cls, dataset):
        if dataset == "gsm8k":
            return cls(candidates=CandidateConfig(min_start_tokens=32, min_gap_tokens=24,
                                                  max_candidates=6, earliest_tokens=[]),
                       fixed_budgets=[64, 128, 256, 512])
        if dataset == "math500":
            return cls(
                generation=GenerationConfig(max_new_tokens=4096),
                candidates=CandidateConfig(
                    max_candidates=8,
                    earliest_tokens=[96, 224, 416, 704, 1088, 1664, 2560, 3456],
                ),
            )
        raise ValueError(f"Unknown pilot dataset: {dataset}")

    def to_dict(self):
        return asdict(self)

    def rollout_key(self):
        settings = self.to_dict()
        del settings["probe"]
        return config_hash(settings)

    def save(self, path):
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(generation=GenerationConfig(**data.pop("generation", {})),
                   candidates=CandidateConfig(**data.pop("candidates", {})),
                   probe=ProbeConfig(**data.pop("probe", {})), **data)
