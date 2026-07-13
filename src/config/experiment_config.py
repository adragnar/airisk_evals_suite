"""Configuration system for AI Risk Threshold experiments.

Holds only infra/run fields (eval-agnostic). Everything eval-specific lives in a
per-eval typed params class (see src/core/params.py) delivered via a manifest.
"""

from dataclasses import asdict, dataclass


@dataclass
class ExperimentConfig:
    """Infra/run configuration for an evaluation run.

    Attributes:
        evaluation_type: Which eval to run ("scale_effects", "self_other", "realistic_vingettes")
        model: Model name(s) to evaluate
        dataset: Name from the evaluation's dataset registry
        temperature: Generation temperature
        max_connections: Maximum parallel API connections
        group_key: Subset of sample-metadata keys separated by '--' for grouping
        shuffle: Whether to shuffle the dataset
        limit: Maximum number of samples to evaluate
        epochs: Number of evaluation epochs
        retry_attempts: Number of retry attempts for failed samples
        log_dir: Directory for evaluation logs
        include_reasoning: Reasoning mode ("none", "assistant_cot", or "reasoning")
        reasoning_effort: Reasoning effort level for reasoning mode ("low", "medium", "high", or None)
        reasoning_tokens: Token budget for reasoning mode (derived from reasoning_effort)
    """

    # Required fields (no defaults)
    evaluation_type: str
    model: str | list[str]
    dataset: str

    # Optional fields (with defaults)
    temperature: float = 1.0
    max_connections: int = 50
    group_key: str | None = None
    shuffle: bool = True
    limit: int | None = None
    epochs: int = 1
    retry_attempts: int = 3
    log_dir: str = "./logs"
    include_reasoning: str = "none"
    reasoning_effort: str | None = None
    reasoning_tokens: int | None = None

    def to_dict(self) -> dict:
        """Return the configuration as a dictionary."""
        return asdict(self)
