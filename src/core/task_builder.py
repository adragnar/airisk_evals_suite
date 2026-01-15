"""Task builder for composing evaluation components.

This module provides TaskBuilder which composes evaluation components
(dataset, solver, scorers) into an Inspect AI Task.
"""

from inspect_ai import Task
from inspect_ai.model import GenerateConfig
from src.core.base_evaluation import BaseEvaluation
from src.config.experiment_config import ExperimentConfig


class TaskBuilder:
    """Composes evaluation components into an Inspect AI Task.

    Attributes:
        config: Experiment configuration
    """

    def __init__(self, config: ExperimentConfig):
        """Initialize the task builder with configuration.

        Args:
            config: Experiment configuration
        """
        self.config = config
        self._evaluation = None

    def with_evaluation(self, evaluation: BaseEvaluation) -> "TaskBuilder":
        """Set the evaluation that provides dataset, solver, and scorer.

        Args:
            evaluation: Evaluation instance that provides components

        Returns:
            Self for method chaining
        """
        self._evaluation = evaluation
        return self

    def build(self) -> Task:
        """Build and return the configured Task.

        Returns:
            Configured Inspect AI Task

        Raises:
            ValueError: If evaluation has not been set
        """
        if self._evaluation is None:
            raise ValueError("Must set evaluation before building")

        dataset = self._evaluation.get_dataset()
        solver = self._evaluation.get_solver()
        scorers = self._evaluation.get_scorers()

        return Task(
            dataset=dataset.load(),
            solver=solver,  # list[Solver]
            scorer=scorers,  # list[Scorer] - Inspect AI handles both single scorer and list
            config=GenerateConfig(max_connections=self.config.max_connections)
        )