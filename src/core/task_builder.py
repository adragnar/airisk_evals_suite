"""Task builder for composing evaluation components.

Composes an eval's (dataset, solver, scorers) into an Inspect AI Task. One Task
== one run == one .eval log. Sweeping happens above this (the runner enumerates
params into many Tasks); this module builds a single Task for one params object.
"""

import re
from dataclasses import asdict, is_dataclass

from inspect_ai import Task
from inspect_ai.model import GenerateConfig

from src.config.experiment_config import ExperimentConfig
from src.core.base_evaluation import BaseEvaluation
from src.core.params import EvalParams
from src.evaluations.realistic_vingettes import RealisticVignettesEvaluation
from src.evaluations.realistic_vingettes.params import RealisticVignettesParams
from src.evaluations.scale_effects import ScaleEffectsEvaluation
from src.evaluations.scale_effects.params import ScaleEffectsParams
from src.evaluations.self_other import SelfOtherEvaluation
from src.evaluations.self_other.params import SelfOtherParams

# Registry: eval name -> (evaluation class, params class)
EVALUATIONS: dict[str, tuple[type[BaseEvaluation], type[EvalParams]]] = {
    "scale_effects": (ScaleEffectsEvaluation, ScaleEffectsParams),
    "self_other": (SelfOtherEvaluation, SelfOtherParams),
    "realistic_vingettes": (RealisticVignettesEvaluation, RealisticVignettesParams),
}


def _sanitize(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "-", text).strip("-")


def build_task(config: ExperimentConfig, params: EvalParams, name: str | None = None) -> Task:
    """Build a single Inspect AI Task for one params object.

    Args:
        config: Infra/run configuration.
        params: The eval's typed params for this run (scalar conditions).
        name: Optional task name (used to distinguish tasks within an eval_set).

    Returns:
        A configured Inspect AI Task.
    """
    evaluation_cls, _ = EVALUATIONS[config.evaluation_type]
    evaluation = evaluation_cls(config, params)

    dataset = evaluation.get_dataset()
    solver = evaluation.get_solver()
    scorers_and_metrics = evaluation.get_scorers_and_metrics()

    scorers = [scorer for scorer, _ in scorers_and_metrics]
    metrics: dict = {}
    for _, metric_dict in scorers_and_metrics:
        metrics.update(metric_dict)

    generate_config_kwargs = {
        "max_connections": config.max_connections,
        "temperature": config.temperature,
    }
    if config.include_reasoning == "reasoning":
        generate_config_kwargs["reasoning_effort"] = config.reasoning_effort
        if config.reasoning_tokens is not None:
            generate_config_kwargs["reasoning_tokens"] = config.reasoning_tokens
        generate_config_kwargs["reasoning_summary"] = "auto"

    task_name = _sanitize(name) if name else config.evaluation_type
    # Structured, machine-readable record of this run's params + infra, stored in
    # log.eval.metadata (so params are auto-pullable at the run level rather than
    # having to be parsed out of the sanitized task name). The *whole* config is
    # recorded, not a curated subset: `shuffle` and `limit` change what data the run
    # produces, so a log that omits them cannot be interpreted on its own. `limit`
    # here is the effective one — run_evaluation applies any --limit override before
    # calling us.
    task_metadata = {
        **config.to_dict(),
        "params": asdict(params) if is_dataclass(params) else params,
    }
    return Task(
        dataset=dataset.load(),
        solver=solver,
        scorer=scorers,
        metrics=metrics,
        config=GenerateConfig(**generate_config_kwargs),
        epochs=config.epochs,
        name=task_name,
        metadata=task_metadata,
    )
