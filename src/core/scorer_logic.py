"""Abstract pattern for stateless scoring logic.

This module provides base classes for implementing scoring logic in a
stateless, functional manner. Each evaluation type implements these methods
as static methods for parsing, validation, and scoring.
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

# Standard NaN value for invalid/missing scores. Must be a number - strings cause errors in Inspect AI.
DEFAULT_NAN = np.nan


class ScorerLogic(ABC):
    """Abstract pattern for stateless scoring logic.

    Each evaluation type implements these two methods as static methods.
    All methods are stateless - no instance state, no config dependency.
    They only use the response string and sample metadata.
    """

    @staticmethod
    @abstractmethod
    def parse_response(response: str) -> Any:
        """Parse raw model response into structured data.

        Args:
            response: Raw string from model completion

        Returns:
            Evaluation-specific parsed response object
        """
        pass

    @staticmethod
    @abstractmethod
    def compute_scores(parsed: Any, metadata: dict[str, Any]) -> dict[str, Any]:
        """Compute all scores from parsed response, including validation metrics.

        Args:
            parsed: Parsed response from parse_response()
            metadata: Sample metadata

        Returns:
            Dictionary with all computed scores (validation + domain-specific)
        """
        pass