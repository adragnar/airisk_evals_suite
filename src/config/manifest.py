"""YAML manifest loading for experiment runs.

A **run** manifest is infra keys + an ``eval:`` name + a ``params:`` block:

    eval: scale_effects
    model: openai/gpt-4o-mini
    dataset: scale_effects_generate
    epochs: 1
    include_reasoning: none
    params:
      prospect_ev: [100, 200]      # every param is a list; the runner enumerates
      high_low_payoff_pct: [0.5]
      N: [5]

A **suite** manifest is a shared ``defaults:`` block + a ``runs:`` list.

``load_run_manifest`` returns ``(ExperimentConfig, [params, ...])`` where the list
is the Cartesian expansion of the ``params:`` block (one item == one run/log).
"""

from pathlib import Path

import yaml

from src.config.experiment_config import ExperimentConfig
from src.core.params import EvalParams, expand_params
from src.core.task_builder import EVALUATIONS

REASONING_CAPABLE_MODELS = [
    "openai/o1",
    "openai/o3",
    "openai/gpt-5",
    "anthropic/claude-sonnet-3-7",
    "anthropic/claude-sonnet-4",
    "anthropic/claude-opus-4",
    "openrouter/anthropic/claude-sonnet-4-5",
]

REASONING_EFFORT_TOKENS_CONVERT = {"low": 1024, "medium": 4096, "high": 8096}

_INFRA_FIELDS = {
    "model", "dataset", "temperature", "max_connections", "group_key", "shuffle",
    "limit", "epochs", "retry_attempts", "log_dir", "include_reasoning", "reasoning_effort",
}


def _validate_reasoning(model, include_reasoning: str, reasoning_effort) -> None:
    if reasoning_effort is not None and include_reasoning != "reasoning":
        raise ValueError("reasoning_effort can only be set when include_reasoning=reasoning")
    if include_reasoning == "reasoning":
        if reasoning_effort is None:
            raise ValueError("reasoning_effort is required when include_reasoning=reasoning")
        models = model if isinstance(model, list) else [model]
        for m in models:
            if not any(m.startswith(prefix) for prefix in REASONING_CAPABLE_MODELS):
                raise ValueError(
                    f"Model '{m}' does not support reasoning traces "
                    f"(prefixes: {', '.join(REASONING_CAPABLE_MODELS)})"
                )


def _build_run(run: dict) -> tuple[ExperimentConfig, list[EvalParams]]:
    run = dict(run)
    if "eval" not in run:
        raise ValueError("manifest run is missing the required 'eval' field")
    eval_name = run.pop("eval")
    if eval_name not in EVALUATIONS:
        raise ValueError(f"Unknown eval '{eval_name}'. Available: {sorted(EVALUATIONS)}")

    params_dict = run.pop("params", {}) or {}
    unknown = set(run) - _INFRA_FIELDS
    if unknown:
        raise ValueError(
            f"Unknown manifest field(s): {sorted(unknown)}. "
            f"Allowed infra fields: {sorted(_INFRA_FIELDS)} (plus 'eval', 'params')"
        )
    for required in ("model", "dataset"):
        if required not in run:
            raise ValueError(f"manifest is missing required infra field '{required}'")

    include_reasoning = run.get("include_reasoning", "none")
    reasoning_effort = run.get("reasoning_effort")
    _validate_reasoning(run["model"], include_reasoning, reasoning_effort)
    reasoning_tokens = (
        REASONING_EFFORT_TOKENS_CONVERT.get(reasoning_effort)
        if include_reasoning == "reasoning"
        else None
    )

    config = ExperimentConfig(evaluation_type=eval_name, reasoning_tokens=reasoning_tokens, **run)
    params_cls = EVALUATIONS[eval_name][1]
    params_list = expand_params(params_dict, params_cls)
    return config, params_list


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_run_manifest(path: str) -> tuple[ExperimentConfig, list[EvalParams]]:
    """Load a single-run manifest into (config, expanded-params-list)."""
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"run manifest {path} must be a YAML mapping")
    return _build_run(data)


def load_suite_manifest(path: str) -> list[tuple[ExperimentConfig, list[EvalParams]]]:
    """Load a suite manifest: shared defaults + a list of runs (deep-merged)."""
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict) or "runs" not in data:
        raise ValueError(f"suite manifest {path} must be a mapping with a 'runs' list")
    defaults = data.get("defaults", {}) or {}
    return [_build_run(_deep_merge(defaults, run)) for run in data["runs"]]
