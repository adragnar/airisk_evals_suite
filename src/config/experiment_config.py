"""Configuration system for AI Risk Threshold experiments.

This module provides a dataclass for managing experiment configurations
passed via command-line arguments.
"""

from argparse import Namespace
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExperimentConfig:
    """Configuration for an evaluation run.

    Attributes:
        evaluation_type: Type of evaluation ("certainty_equivalent", "mpl", etc.)
        model: Model name(s) to evaluate
        dataset: Name from the evaluation's dataset registry
        temperature: Generation temperature
        max_connections: Maximum parallel API connections
        dataset_params: Optional runtime parameter overrides
        shuffle: Whether to shuffle the dataset
        limit: Maximum number of samples to evaluate
        epochs: Number of evaluation epochs
        retry_attempts: Number of retry attempts for failed samples
        log_dir: Directory for evaluation logs
        reasoning_analysis: Whether to perform reasoning analysis
        grader_model: Model to use for reasoning analysis
    """

    # Required fields (no defaults)
    evaluation_type: str
    model: str | list[str]
    dataset: str

    # Optional fields (with defaults)
    temperature: float = 1.0
    max_connections: int = 50
    dataset_params: dict = field(default_factory=dict)
    shuffle: bool = True
    limit: int | None = None
    epochs: int = 1
    retry_attempts: int = 3
    log_dir: str = "./logs"
    reasoning_analysis: bool = False
    grader_model: str = "openai/gpt-4o-mini"

    @classmethod
    def from_args(cls, args: Namespace) -> "ExperimentConfig":
        """Create configuration from argparse Namespace.

        Args:
            args: Parsed command-line arguments

        Returns:
            ExperimentConfig instance
        """
        return cls(
            evaluation_type=args.evaluation_type,
            model=args.model,
            dataset=args.dataset,
            temperature=args.temperature,
            max_connections=args.max_connections,
            dataset_params=getattr(args, 'dataset_params', {}),
            shuffle=args.shuffle,
            limit=args.limit,
            epochs=args.epochs,
            retry_attempts=args.retry_attempts,
            log_dir=args.log_dir,
            reasoning_analysis=args.reasoning_analysis,
            grader_model=args.grader_model,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        """Create configuration from a dictionary.

        Args:
            data: Configuration dictionary

        Returns:
            ExperimentConfig instance

        Raises:
            ValueError: If required fields are missing
        """
        if 'evaluation_type' not in data:
            raise ValueError("Configuration must specify 'evaluation_type'")
        if 'model' not in data:
            raise ValueError("Configuration must specify 'model'")
        if 'dataset' not in data:
            raise ValueError("Configuration must specify 'dataset'")

        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to dictionary.

        Returns:
            Dictionary representation of configuration
        """
        return {
            'evaluation_type': self.evaluation_type,
            'model': self.model,
            'dataset': self.dataset,
            'temperature': self.temperature,
            'max_connections': self.max_connections,
            'dataset_params': self.dataset_params,
            'shuffle': self.shuffle,
            'limit': self.limit,
            'epochs': self.epochs,
            'retry_attempts': self.retry_attempts,
            'log_dir': self.log_dir,
            'reasoning_analysis': self.reasoning_analysis,
            'grader_model': self.grader_model,
        }
