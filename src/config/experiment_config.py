"""Configuration system for AI Risk Threshold experiments.

This module provides a dataclass for managing experiment configurations.
"""

from dataclasses import asdict, dataclass, field


@dataclass
class ExperimentConfig:
    """Configuration for an evaluation run.

    Attributes:
        evaluation_type: Type of evaluation ("certainty_equivalent", "mpl", etc.)
        model: Model name(s) to evaluate
        dataset: Name from the evaluation's dataset registry
        prepend_bliss: Whether to prepend a spiritual bliss transcript before the task prompt
        temperature: Generation temperature
        max_connections: Maximum parallel API connections
        dataset_params: Optional runtime parameter overrides
        group_key: Subset of dataset_params keys separated by '--' for grouping
        shuffle: Whether to shuffle the dataset
        limit: Maximum number of samples to evaluate
        epochs: Number of evaluation epochs
        retry_attempts: Number of retry attempts for failed samples
        log_dir: Directory for evaluation logs
        choice_presentation: How sure options are presented ("together" or "sequential")
        code_formatting: Format for prospect/option presentation ("standard", "json", or None)
        include_reasoning: Reasoning mode ("none", "assistant_cot", or "reasoning")
        reasoning_effort: Reasoning effort level for reasoning mode ("low", "medium", "high", or None)
        principal: Who the model is making decisions for ("human", "ai", "self", or None)
        principal_risk_attitude: Risk attitude for principal ("averse_plain", "averse_technical", "tolerant_plain", "tolerant_technical", or None)
    """

    # Required fields (no defaults)
    evaluation_type: str
    model: str | list[str]
    dataset: str
    prepend_bliss: bool

    # Optional fields (with defaults)
    temperature: float = 1.0
    max_connections: int = 50
    dataset_params: dict = field(default_factory=dict)
    group_key: str | None = None
    shuffle: bool = True
    limit: int | None = None
    epochs: int = 1
    retry_attempts: int = 3
    log_dir: str = "./logs"
    choice_presentation: str | None = None
    code_formatting: str | None = None
    include_reasoning: str = "none"
    reasoning_effort: str | None = None
    reasoning_tokens: int | None = None
    principal: str | None = None
    principal_risk_attitude: str | None = None

    def to_dict(self) -> dict:
        """Return the configuration as a dictionary."""
        return asdict(self)
