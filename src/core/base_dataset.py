"""Abstract base class for evaluation datasets.

This module provides the base class for loading and managing evaluation datasets.
Each subclass defines a DATASETS registry that maps dataset names to their
configuration (either file paths or generator functions).
"""

from abc import ABC, abstractmethod
from typing import Iterator, Any
from inspect_ai.dataset import Sample, Dataset, csv_dataset, MemoryDataset
from src.config.experiment_config import ExperimentConfig


class BaseDataset(ABC):
    """Abstract base class for evaluation datasets.

    Each subclass should define a DATASETS class variable that maps dataset names
    to their configuration (either file paths or generator functions).

    Attributes:
        config: Experiment configuration
        DATASETS: Registry of available datasets (defined by subclasses)
    """

    # Each subclass defines this registry
    DATASETS: dict[str, dict] = {}

    def __init__(self, dataset_name: str, shuffle: bool, dataset_params: dict):
        """Initialize the dataset with configuration.

        Args:
            config: Experiment configuration
        """
        self.dataset_name = dataset_name
        self.shuffle = shuffle
        self.dataset_params = dataset_params

    @abstractmethod
    def record_to_sample(self, record: dict) -> Sample:
        """Convert a raw data record to an Inspect AI Sample.

        Must be implemented by each evaluation type to format prompts correctly.

        Args:
            record: Raw data record from CSV or generator

        Returns:
            Inspect AI Sample object
        """
        pass

    @abstractmethod
    def get_required_fields(self) -> list[str]:
        """Return list of required fields in each record.

        Returns:
            List of field names that must be present in each record
        """
        pass

    def load(self) -> Dataset:
        """Load dataset from the registry.

        Looks up the dataset name in the DATASETS registry and loads it
        either from a file or by generating records programmatically.

        Returns:
            Loaded Dataset object

        Raises:
            ValueError: If dataset name is not in registry or has invalid type
        """
        dataset_name = self.dataset_name

        if dataset_name not in self.DATASETS:
            raise ValueError(
                f"Unknown dataset '{dataset_name}' for {self.__class__.__name__}. "
                f"Available datasets: {list(self.DATASETS.keys())}\n"
                f"To add a new dataset, register it in the DATASETS class variable."
            )

        dataset_config = self.DATASETS[dataset_name]

        if dataset_config["type"] == "file":
            return self._load_from_file(dataset_config)
        elif dataset_config["type"] == "generator":
            return self._load_from_generator(dataset_config)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_config['type']}")

    def _load_from_file(self, dataset_config: dict) -> Dataset:
        """Load dataset from a CSV file.

        Args:
            dataset_config: Configuration dictionary with 'path' key

        Returns:
            Dataset loaded from file
        """
        return csv_dataset(
            dataset_config["path"],
            self.record_to_sample,
            shuffle=self.shuffle
        )

    def _load_from_generator(self, dataset_config: dict) -> Dataset:
        """Generate dataset programmatically.

        Args:
            dataset_config: Configuration dictionary with 'generator_fn' and
                          optional 'required_params' keys

        Returns:
            Generated Dataset object

        Raises:
            ValueError: If required parameters are missing from dataset_params
        """
        # Validate required params are provided
        required_params = dataset_config.get("required_params", [])
        missing = [p for p in required_params if p not in self.dataset_params]
        if missing:
            raise ValueError(
                f"Missing required parameters for generator dataset: {missing}. "
                f"Provide these via --dataset_params."
            )

        # Use only user-provided params
        params = self.dataset_params

        # Call the generator function by name
        generator_fn_name = dataset_config["generator_fn"]
        generator_fn = getattr(self, generator_fn_name)
        records = generator_fn(**params)

        samples = [self.record_to_sample(r) for r in records]
        return MemoryDataset(samples, shuffled=self.shuffle)

    def validate_record(self, record: dict) -> bool:
        """Validate that a record has all required fields.

        Args:
            record: Data record to validate

        Returns:
            True if record has all required fields
        """
        required = set(self.get_required_fields())
        return required.issubset(record.keys())