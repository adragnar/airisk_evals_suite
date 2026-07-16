"""Abstract base class for evaluation datasets.

This module provides the eval-agnostic dataset loader. The base owns only the
generic plumbing: record production is delegated to ``generate_records`` and the
"melt" of one record into per-option samples is delegated to ``expand_record``.
Everything domain-specific (how records are computed/loaded, how a prompt is
rendered) lives in the eval subclass; the base only reads the neutral core keys
``item_id``/``n``/``n_total`` and passes all other fields through untouched.
"""

from abc import ABC, abstractmethod

import pandas as pd
from inspect_ai.dataset import Dataset, MemoryDataset, Sample


class BaseDataset(ABC):
    """Abstract base class for evaluation datasets.

    Each subclass defines a ``DATASETS`` registry mapping dataset names to a
    config dict. Two ``type`` values are supported:
      - ``"generated"`` (the common case): ``load()`` calls the subclass's
        ``generate_records()``, which produces raw records from ``self.dataset_params``
        (computed, read from JSON, enumerated, ...).
      - ``"file"``: a CSV convenience path (read into records via pandas). No
        current eval uses it, but it is retained for future file-backed evals.

    Each raw record is expanded into one or more option-rows by ``expand_record``,
    and the base turns each option-row into an Inspect ``Sample``.
    """

    # Each subclass defines this registry
    DATASETS: dict[str, dict] = {}

    def __init__(self, dataset_name: str, shuffle: bool, params, group_key: str | None = None):
        """Initialize the dataset with configuration.

        Args:
            dataset_name: Name of the dataset from the registry
            shuffle: Whether to shuffle the dataset
            params: The eval's typed params object (one run's scalar conditions),
                consumed by ``generate_records``/``expand_record``.
            group_key: Subset of metadata keys separated by '--' for grouping
        """
        self.dataset_name = dataset_name
        self.shuffle = shuffle
        self.params = params

        self._validate_group_key(group_key)
        self.group_key = group_key

    # ------------------------------------------------------------------
    # Abstract hooks — where per-eval diversity lives
    # ------------------------------------------------------------------

    @abstractmethod
    def generate_records(self) -> list[dict]:
        """Produce the raw records for this dataset.

        The eval reads ``self.params`` (and/or its ``DATASETS`` entry) and
        returns a list of plain dicts, one per item. Each dict may carry an
        ``id`` field; if absent, the base assigns a running integer.
        """
        pass

    @abstractmethod
    def expand_record(self, record: dict) -> list[dict]:
        """Melt one record into option-rows.

        Returns a list of dicts, each carrying ``input_text`` (the rendered
        single-option prompt) plus any domain fields the eval wants logged
        (``option_value``, ``subject``, ``level``, ...). The eval does **not**
        set the core keys ``item_id``/``n``/``n_total`` — the base assigns those.
        Returning a single-element list covers the 1:1 (no-melt) case.
        """
        pass

    @abstractmethod
    def get_required_fields(self) -> list[str]:
        """Return the metadata keys this eval exposes for grouping.

        Used only to validate ``group_key``. The neutral core keys
        (``item_id``/``n``/``n_total``) are always allowed in addition.
        """
        pass

    # ------------------------------------------------------------------
    # Generic plumbing — owned by the base
    # ------------------------------------------------------------------

    def _validate_group_key(self, group_key: str | None) -> None:
        """Validate that group_key only references allowed metadata keys."""
        if group_key is None:
            return

        group_keys = [k for k in group_key.split("--") if k]  # Filter empty strings
        if not group_keys:
            raise ValueError("group_key cannot be empty or contain only separators")

        allowed = set(self.get_required_fields()) | {"item_id", "n", "n_total"}
        invalid_keys = [k for k in group_keys if k not in allowed]
        if invalid_keys:
            raise ValueError(
                f"Invalid group_key: keys {invalid_keys} not in allowed grouping keys. "
                f"Available keys: {sorted(allowed)}"
            )

    def validate_option_rows(self, rows: list[dict], record: dict) -> None:
        """Hook: enforce a schema on ``expand_record``'s output. No-op by default.

        Subclasses that require every option-row to carry a fixed set of fields
        override this (see ``MPLDataset``). The base stays agnostic so that an
        eval which is not shaped like a lottery is not forced into one.
        """
        return None

    @staticmethod
    def _ensure_id(record: dict, index: int) -> dict:
        """Guarantee the record has an ``id`` so ``item_id`` is always defined."""
        if record.get("id") is None:
            return {**record, "id": index + 1}
        return record

    def _option_row_to_sample(self, option_row: dict) -> Sample:
        """Turn one option-row (with core keys already assigned) into a Sample."""
        metadata = {k: v for k, v in option_row.items() if k != "input_text"}
        return Sample(
            input=option_row["input_text"],
            target="NA",
            id=f"{option_row['item_id']}_n{option_row['n']}",
            metadata=metadata,
        )

    def record_to_samples(self, record: dict) -> list[Sample]:
        """Expand one record into Samples, assigning core keys and group values.

        The base enumerates ``expand_record``'s output to assign ``item_id``
        (from ``record['id']``), ``n`` (1-based row position), and ``n_total``
        (row count), guaranteeing unique ``Sample.id``s.
        """
        rows = self.expand_record(record)
        self.validate_option_rows(rows, record)
        n_total = len(rows)
        samples: list[Sample] = []
        for k, row in enumerate(rows):
            option_row = {**row, "item_id": record["id"], "n": k + 1, "n_total": n_total}
            samples.append(self._option_row_to_sample(option_row))

        if self.group_key is not None:
            for s in samples:
                group_values = [str(s.metadata[g]) for g in self.group_key.split("--") if g]
                s.metadata[self.group_key] = "--".join(group_values)

        return samples

    def load(self) -> Dataset:
        """Load the dataset: produce records, melt each into samples.

        Raises:
            ValueError: If the dataset name is not in the registry or has an
                unknown type.
        """
        if self.dataset_name not in self.DATASETS:
            raise ValueError(
                f"Unknown dataset '{self.dataset_name}' for {self.__class__.__name__}. "
                f"Available datasets: {list(self.DATASETS.keys())}"
            )

        dataset_config = self.DATASETS[self.dataset_name]
        dataset_type = dataset_config.get("type", "generated")

        if dataset_type == "file":
            records = pd.read_csv(dataset_config["path"]).to_dict(orient="records")
        elif dataset_type == "generated":
            records = self.generate_records()
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

        samples = [
            s
            for i, r in enumerate(records)
            for s in self.record_to_samples(self._ensure_id(r, i))
        ]
        return MemoryDataset(samples, shuffled=self.shuffle)
