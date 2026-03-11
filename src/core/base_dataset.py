"""Abstract base class for evaluation datasets.

This module provides the base class for loading and managing evaluation datasets.
Each subclass defines a DATASETS registry that maps dataset names to their
configuration (either file paths or generator functions).
"""

from abc import ABC, abstractmethod
from typing import Iterator, Any
from inspect_ai.dataset import Sample, Dataset, csv_dataset, json_dataset, MemoryDataset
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

    def __init__(self, dataset_name: str, shuffle: bool, dataset_params: dict, group_key: str | None = None):
        """Initialize the dataset with configuration.

        Args:
            dataset_name: Name of the dataset from the registry
            shuffle: Whether to shuffle the dataset
            dataset_params: Runtime parameter overrides
            group_key: Subset of dataset_params keys separated by '--' for grouping
        """
        self.dataset_name = dataset_name
        self.shuffle = shuffle
        self.dataset_params = dataset_params
        
        self._validate_group_key(group_key)
        self.group_key = group_key

    def _validate_group_key(self, group_key: str | None) -> None:
        """Validate that group_key contains only keys present in dataset_params.

        Raises:
            ValueError: If group_key is empty or contains keys not in dataset_params
        """
        if group_key is None:
            return

        group_keys = [k for k in group_key.split("--") if k]  # Filter empty strings
        if not group_keys:
            raise ValueError("group_key cannot be empty or contain only separators")

        invalid_keys = [k for k in group_keys if k not in self.dataset_params]
        if invalid_keys:
            raise ValueError(
                f"Invalid group_key: keys {invalid_keys} not found in dataset_params. "
                f"Available keys: {list(self.dataset_params.keys())}"
            )

    @abstractmethod
    def _record_to_sample(self, record: dict) -> Sample:
        """Convert a raw data record to an Inspect AI Sample.

        Must be implemented by each evaluation type to format prompts correctly.

        Args:
            record: Raw data record from CSV or generator

        Returns:
            Inspect AI Sample object
        """
        pass



    def record_to_sample(self, record: dict) -> Sample:
        """Convert a raw data record to an Inspect AI Sample.

        Must be implemented by each evaluation type to format prompts correctly. In _record_to sample. This is standard post-processing.

        Args:
            record: Raw data record from CSV or generator

        Returns:
            Inspect AI Sample object
        """
        sample = self._record_to_sample(record)
        if self.group_key is not None:
            group_values = [str(record[k]) for k in self.group_key.split("--")]
            sample.metadata[self.group_key] = "--".join(group_values)

        return sample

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
        """Load dataset from a CSV or JSON file.

        Args:
            dataset_config: Configuration dictionary with 'path' key

        Returns:
            Dataset loaded from file
        """
        path = dataset_config["path"]
        if path.endswith(".json"):
            return json_dataset(
                path,
                self.record_to_sample,
                shuffle=self.shuffle
            )
        return csv_dataset(
            path,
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
        generator_fn = dataset_config["generator_fn"]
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