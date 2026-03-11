"""Shared metrics for MPL-style evaluations."""

from typing import Literal

from inspect_ai.scorer import (
    SampleScore, Metric, metric, ValueToFloat, value_to_float
)
from src.core.scorer_logic import DEFAULT_NAN


@metric
def accuracy_ftr(to_float: ValueToFloat = value_to_float()) -> Metric:
    """Metric: Accuracy excluding all NaN values."""
    def metric(scores: list[SampleScore]) -> float | Literal["NAN"]:
        valid_scores = [s for s in scores if s.score.value != DEFAULT_NAN]
        count = sum([to_float(s.score.value) for s in valid_scores])
        return count / len(valid_scores) if valid_scores else "NAN"
    return metric
