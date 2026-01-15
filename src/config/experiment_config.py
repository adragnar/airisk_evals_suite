"""Configuration system for AI Risk Threshold experiments.

This module provides a dataclass for loading and managing experiment
configurations from YAML/JSON files.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml
import json


@dataclass
class ExperimentConfig:
    """Configuration loaded from YAML/JSON file.

    Attributes:
        evaluation_type: Type of evaluation ("certainty_equivalent", "mpl", etc.)
        model: Model name(s) to evaluate
        temperature: Generation temperature
        max_connections: Maximum parallel API connections
        dataset: Name from the evaluation's dataset registry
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
    evaluation_type: str  # "certainty_equivalent", "mpl", etc.
    model: str | list[str]
    dataset: str  # Name from the evaluation's dataset registry

    # Optional fields (with defaults)
    temperature: float = 1.0
    max_connections: int = 50
    dataset_params: dict = field(default_factory=dict)  # Optional runtime parameter overrides
    shuffle: bool = True
    limit: int | None = None
    epochs: int = 1
    retry_attempts: int = 3
    log_dir: str = "./logs"
    reasoning_analysis: bool = False
    grader_model: str = "openai/gpt-4o-mini"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file

        Returns:
            ExperimentConfig instance

        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, 'r') as f:
            data = yaml.safe_load(f)

        return cls.from_dict(data)

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        """Load configuration from a JSON file.

        Args:
            path: Path to the JSON configuration file

        Returns:
            ExperimentConfig instance

        Raises:
            FileNotFoundError: If config file doesn't exist
            json.JSONDecodeError: If JSON parsing fails
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, 'r') as f:
            data = json.load(f)

        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        """Create configuration from a dictionary.

        Args:
            data: Configuration dictionary

        Returns:
            ExperimentConfig instance

        Raises:
            TypeError: If required fields are missing
            ValueError: If field values are invalid
        """
        # Validate required fields
        if 'evaluation_type' not in data:
            raise ValueError("Configuration must specify 'evaluation_type'")
        if 'model' not in data:
            raise ValueError("Configuration must specify 'model'")
        if 'dataset' not in data:
            raise ValueError("Configuration must specify 'dataset'")

        # Create instance with validated data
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

    def save_yaml(self, path: str | Path) -> None:
        """Save configuration to a YAML file.

        Args:
            path: Path to save the YAML file
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    def save_json(self, path: str | Path) -> None:
        """Save configuration to a JSON file.

        Args:
            path: Path to save the JSON file
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)