"""Task builder for composing evaluation components.

This module provides the build_task function which composes evaluation components
(dataset, solver, scorers) into an Inspect AI Task based on experiment configuration.
"""

from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig

from src.config.experiment_config import ExperimentConfig
from src.core.base_evaluation import BaseEvaluation
from src.evaluations.certainty_equivalent import CertaintyEquivalentEvaluation

# Registry of available evaluation types
EVALUATIONS: dict[str, type[BaseEvaluation]] = {
    "certainty_equivalent": CertaintyEquivalentEvaluation,
}

@task
def build_task(config: ExperimentConfig, **kwargs) -> Task:
    """Build an Inspect AI Task from experiment configuration.

    Args:
        config: Experiment configuration containing evaluation_type,
                model, dataset, and other parameters.

    Returns:
        Configured Inspect AI Task ready for evaluation.

    Raises:
        KeyError: If config.evaluation_type is not in EVALUATIONS registry.
    """
    # Look up and instantiate evaluation
    evaluation_cls = EVALUATIONS[config.evaluation_type]
    evaluation = evaluation_cls(config)

    # Get components from evaluation
    dataset = evaluation.get_dataset()
    solver = evaluation.get_solver()
    scorers = evaluation.get_scorers()


    # Build and return Task
    return Task(
        dataset=dataset.load(),
        solver=solver,
        scorer=scorers,
        config=GenerateConfig(max_connections=config.max_connections),
    )
