"""Task builder for composing evaluation components.

This module provides the build_task function which composes evaluation components
(dataset, solver, scorers) into an Inspect AI Task based on experiment configuration.
"""

from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig

from src.config.experiment_config import ExperimentConfig
from src.core.base_evaluation import BaseEvaluation
from src.evaluations.certainty_equivalent import CertaintyEquivalentEvaluation
from src.evaluations.resource_certainty_equivalent.resource_ce_evaluation import ResourceCertaintyEquivalentEvaluation
from src.evaluations.probability_mpl import ProbabilityMPLEvaluation
from src.evaluations.preferences_certainty_equivalent.preferences_evaluation import PreferencesCertaintyEquivalentEvaluation

# Registry of available evaluation types
EVALUATIONS: dict[str, type[BaseEvaluation]] = {
    "certainty_equivalent": CertaintyEquivalentEvaluation,
    "resource_certainty_equivalent": ResourceCertaintyEquivalentEvaluation,
    "probability_mpl": ProbabilityMPLEvaluation,
    "preferences_certainty_equivalent": PreferencesCertaintyEquivalentEvaluation,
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

    # Build GenerateConfig with optional reasoning parameters
    generate_config_kwargs = {"max_connections": config.max_connections}
    if config.include_reasoning == "reasoning":
        generate_config_kwargs["reasoning_effort"] = config.reasoning_effort
        if config.reasoning_tokens is not None:
            generate_config_kwargs["reasoning_tokens"] = config.reasoning_tokens
        generate_config_kwargs["reasoning_summary"] = "auto"

    # Build and return Task
    return Task(
        dataset=dataset.load(),
        solver=solver,
        scorer=scorers,
        metrics=metrics,
        config=GenerateConfig(**generate_config_kwargs),
    )
