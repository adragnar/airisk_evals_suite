"""Abstract base class for evaluation types.

This module provides the base class that all evaluation types must extend.
Each evaluation provides dataset, solver, and scorer components.
"""

from abc import ABC, abstractmethod
from inspect_ai.solver import Solver
from inspect_ai.scorer import Scorer, grouped
from src.config.experiment_config import ExperimentConfig
from inspect_ai.scorer import MetricProtocol


class BaseEvaluation(ABC):
    """Abstract base class for evaluation types.

    Each evaluation provides dataset, solver, and scorer components.
    Scorers are created once during __init__ and cached for reuse.

    Attributes:
        config: Experiment configuration
    """

    def __init__(self, config: ExperimentConfig, params=None):
        """Initialize the evaluation with configuration and typed params.

        Args:
            config: Experiment (infra) configuration
            params: The eval's typed params object for this run
        """
        self.config = config
        self.params = params

    def metrics_for(self, value_key: str, metrics: list[MetricProtocol]) -> dict[str, list[MetricProtocol]]:
        """Build the metric dict for one score value key, applying ``group_key`` if set.

        Args:
            value_key: The key in the scorer's ``Score.value`` dict to aggregate.
            metrics: The metrics to apply to it.

        Returns:
            ``{value_key: metrics}``, with each metric wrapped in ``grouped()`` when
            the run sets a ``group_key``.
        """
        if self.config.group_key is not None:
            metrics = [grouped(m, self.config.group_key) for m in metrics]
        return {value_key: metrics}

    @abstractmethod
    def get_dataset(self) -> "BaseDataset":
        """Return the dataset component for this evaluation.

        Returns:
            BaseDataset instance for loading evaluation data
        """
        pass

    @abstractmethod
    def get_solver(self) -> list[Solver]:
        """Return the solver chain for this evaluation.

        Returns a list of Inspect AI Solver components, typically:
        [system_message(...), prompt_template(...), generate()]

        Returns:
            List of Inspect AI Solver components
        """
        pass

    @abstractmethod
    def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]:
        """Return the list of scorers for this evaluation.

        Scorers should be created once in __init__ and cached,
        not created on-the-fly, to ensure Inspect AI can compile them properly.

        Returns:
            List of tuples containing (scorer, dict(scorer_value_name:metrics_list)) tuples
        """
        pass