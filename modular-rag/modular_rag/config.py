from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Config:
    router: str = "adaptive"
    reranker: str = "mmr"
    generator: str = "openai"
    candidate_k: int = 10
    top_k: int = 4
    max_per_document: int = 2
    context_chars: int = 10000
    mmr_lambda: float = 0.8
    min_similarity: float = 0.30
    model: str = "gpt-6-luna"
    reasoning_effort: str = "low"
    max_output_tokens: int = 1200

    def __post_init__(self):
        for name, allowed in (("router", {"adaptive", "semantic", "keyword"}),
                              ("reranker", {"mmr", "identity"}),
                              ("generator", {"openai", "extractive"})):
            if getattr(self, name) not in allowed:
                raise ValueError(f"Unknown {name}: {getattr(self, name)}")
        for name in ("candidate_k", "top_k", "max_per_document", "context_chars", "max_output_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not self.top_k <= self.candidate_k <= 100:
            raise ValueError("Require top_k <= candidate_k <= 100.")
        if self.context_chars > 50000:
            raise ValueError("context_chars must be <= 50000.")
        for name, lower, upper in (("mmr_lambda", 0, 1), ("min_similarity", -1, 1)):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"{name} must be between {lower} and {upper}.")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model cannot be empty.")
        if self.reasoning_effort not in {"none", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("Unsupported reasoning effort.")

    @classmethod
    def load(cls, path: Path | None = None):
        if path is None:
            return cls()
        try:
            return cls(**json.loads(path.read_text(encoding="utf-8")))
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid configuration in {path}: {error}") from error

    def to_dict(self):
        return asdict(self)
