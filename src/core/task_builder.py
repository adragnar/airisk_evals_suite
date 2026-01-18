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
    scorers_and_metrics = evaluation.get_scorers_and_metrics()

    scorers = [scorer for scorer, _ in scorers_and_metrics]
    
    # Merge all metric dictionaries into one mega dictionary
    metrics = {}
    for _, metric_dict in scorers_and_metrics:
        metrics.update(metric_dict)
    

    # from src.evaluations.certainty_equivalent.scorer import is_output_valid, is_consistent, is_ev_tracking, test_metric, is_reasoning_ev_aware
    # Build and return Task
    return Task(
        dataset=dataset.load(),
        solver=solver,
        scorer=scorers,
        metrics=metrics,
        # # metrics={"is_output_valid": [test_metric()], "is_consistent": [test_metric()], "is_ev_tracking": [test_metric()], "is_reasoning_ev_aware": [test_metric()]},
        # # metrics=[is_output_valid(), is_consistent(), is_ev_tracking(), is_reasoning_ev_aware()],
        # metrics=[test_metric()],
        config=GenerateConfig(max_connections=config.max_connections),
    )
