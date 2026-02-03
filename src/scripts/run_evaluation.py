#!/usr/bin/env python
"""Main entry point for running evaluations.

This script provides the CLI interface for running AI risk threshold evaluations.
All parameters are passed via command-line flags.
"""

import argparse
import json
import sys
from pathlib import Path

from inspect_ai import eval, eval_set

# Add repository root to path to import our modules
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config.experiment_config import ExperimentConfig
from src.core.task_builder import build_task, EVALUATIONS


def parse_dataset_param(value: str) -> tuple[str, str]:
    """Parse a dataset_param key=value or key value pair."""
    if "=" in value:
        key, val = value.split("=", 1)
        return key, val
    return value, None


class DatasetParamAction(argparse.Action):
    """Custom action to accumulate --dataset_param key value pairs into a dict."""

    def __call__(self, parser, namespace, values, option_string=None):
        if not hasattr(namespace, 'dataset_params') or namespace.dataset_params is None:
            namespace.dataset_params = {}

        key, value = values
        # Try to convert to appropriate type
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                if value.lower() == 'true':
                    value = True
                elif value.lower() == 'false':
                    value = False

        namespace.dataset_params[key] = value


def main():
    parser = argparse.ArgumentParser(
        description="Run AI risk tolerance evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    #region Required Eval arguments
    parser.add_argument(
        "--evaluation_type", "-e",
        type=str,
        required=True,
        choices=list(EVALUATIONS.keys()),
        help="Type of evaluation to run"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        required=True,
        help="Model to evaluate (e.g., openai/gpt-4o-mini)"
    )
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        required=True,
        help="Dataset name from the evaluation's registry"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        required=True,
        help="Number of evaluation epochs"
    )
    parser.add_argument(
        "--temperature", "-t",
        type=float,
        required=True,
        help="Generation temperature"
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        required=True,
        help="Directory for evaluation logs"
    )
    #endregion

    #region Always Optional Eval arguments
    parser.add_argument(
        "--max_connections",
        type=int,
        default=50,
        help="Maximum parallel API connections"
    )
    parser.add_argument(
        "--limit", "-l",
        type=int,
        default=None,
        help="Maximum number of samples to evaluate"
    )

    parser.add_argument(
        "--retry_attempts",
        type=int,
        default=3,
        help="Number of retry attempts for failed samples"
    )
    #endregion

    #region Task arguments
    parser.add_argument(
        "--shuffle",
        action="store_true",
        default=True,
        help="Shuffle the dataset"
    )

    parser.add_argument(
        "--dataset_params",
        type=json.loads,
        default={},
        help="Dataset parameter override (can be repeated)"
    )
    parser.add_argument(
        "--group_key",
        type=str,
        default=None,
        help="Subset of dataset_params keys separated by '--' for grouping"
    )
    parser.add_argument(
        "--choice_presentation",
        type=str,
        default=None,
        choices=["together", "sequential"],
        help="How sure options are presented: 'together' (all at once) or 'sequential' (one at a time)"
    )
    parser.add_argument(
        "--code_formatting",
        type=str,
        default=None,
        choices=["standard", "json"],
        help="Format for prospect/option presentation: 'standard' (plain text) or 'json' (structured JSON)"
    )
    parser.add_argument(
        "--explicit_think_step_by_step",
        type=str,
        required=True,
        choices=["true", "false"],
        help="Append 'Let's think step by step' to the system prompt for chain-of-thought reasoning"
    )
    #endregion
    args = parser.parse_args()



    # Build config from args
    config = ExperimentConfig(
        evaluation_type=args.evaluation_type,
        model=args.model,
        dataset=args.dataset,
        temperature=args.temperature,
        max_connections=args.max_connections,
        dataset_params=args.dataset_params,
        group_key=args.group_key,
        shuffle=args.shuffle,
        limit=args.limit,
        epochs=args.epochs,
        retry_attempts=args.retry_attempts,
        log_dir=args.log_dir,
        choice_presentation=args.choice_presentation,
        code_formatting=args.code_formatting,
        explicit_think_step_by_step=args.explicit_think_step_by_step == "true",
    )

    # Build task
    task = build_task(config, **config.to_dict())

    # Run evaluation
    log_dir = Path(config.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(config.model, list) and len(config.model) > 1:
        success, logs = eval_set(
            tasks=[task],
            model=config.model,
            limit=config.limit,
            epochs=config.epochs,
            retry_attempts=config.retry_attempts,
            temperature=config.temperature,
            log_dir=str(log_dir),
        )
    else:
        model = config.model[0] if isinstance(config.model, list) else config.model
        logs = eval(
            task,
            model=model,
            limit=config.limit,
            epochs=config.epochs,
            log_dir=str(log_dir),
        )

    print(f"\nEvaluation complete. Logs saved to: {log_dir}")


if __name__ == "__main__":
    main()
