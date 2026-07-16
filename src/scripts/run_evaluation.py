#!/usr/bin/env python
"""Main entry point for running evaluations from YAML manifests.

    uv run python -m src.scripts.run_evaluation --manifest experiment.yaml --name my_run
    uv run python -m src.scripts.run_evaluation --suite suite.yaml --name my_sweep

Every param in a manifest's ``params:`` block is a list; the runner Cartesian-
expands them, so each combination becomes its own Task (its own .eval log). When
a run yields more than one task they run together as a single ``eval_set`` (with
retry/resume); a single task runs via ``eval``. Results land in
``logs/<num>_<name>/`` (created + git-snapshotted by setup_experiment.sh).
"""

import argparse
import shutil
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

from inspect_ai import eval, eval_set

# Add repository root to path to import our modules
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.analysis.log_to_csv import extract_dir
from src.config.experiment_config import ExperimentConfig
from src.config.manifest import load_run_manifest, load_suite_manifest
from src.core.params import EvalParams
from src.core.task_builder import build_task


def _task_label(config: ExperimentConfig, params: EvalParams) -> str:
    """Readable task name encoding the scalar sweep-condition values."""
    parts = [config.evaluation_type]
    for f in fields(params):
        value = getattr(params, f.name)
        if not isinstance(value, list):
            parts.append(f"{f.name}={value}")
    return "_".join(parts)


def _setup_batch_dir(name: str, log_base: str) -> str:
    """Create logs/<num>_<name>/ with a git snapshot; return its path."""
    result = subprocess.run(
        ["bash", "experiments/setup_experiment.sh", name, log_base],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def _run(tasks: list, config: ExperimentConfig, log_dir: str) -> None:
    """Run one config's tasks: eval_set for a set, eval for a single task."""
    model = config.model
    multi_model = isinstance(model, list) and len(model) > 1
    if len(tasks) > 1 or multi_model:
        eval_set(
            tasks=tasks,
            model=model,
            log_dir=log_dir,
            limit=config.limit,
            retry_attempts=config.retry_attempts,
        )
    else:
        eval(
            tasks[0],
            model=model[0] if isinstance(model, list) else model,
            log_dir=log_dir,
            limit=config.limit,
        )


def _extract_csvs(batch_dir: str) -> None:
    """Write an analysis CSV beside each .eval log in the batch dir.

    Never raises. The eval has already completed and its .eval files — the source of
    truth, and the expensive part — are safely on disk; a bug in extraction must not
    turn a successful (and paid-for) run into a failure. Re-run with
    ``src.scripts.extract_csv`` to see the error properly.
    """
    try:
        written, skipped = extract_dir(Path(batch_dir))
        for path, reason in skipped:
            print(f"  skipped CSV for {path.name}: {reason}")
        print(f"Wrote {len(written)} CSV(s) to {batch_dir}")
    except Exception as e:  # noqa: BLE001 - see docstring
        print(f"\nWARNING: CSV extraction failed ({e}). The .eval logs are unaffected.")
        print(f"Retry with: uv run python -m src.scripts.extract_csv --log-dir {batch_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI risk evaluations from a YAML manifest")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=str, help="Path to a single-run manifest YAML")
    group.add_argument("--suite", type=str, help="Path to a suite manifest YAML")
    parser.add_argument("--name", type=str, required=True, help="Experiment name -> logs/<num>_<name>/")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Override the manifest sample limit (max samples per task/log). Handy for quick runs.",
    )
    parser.add_argument(
        "--no-csv", action="store_true",
        help="Skip writing the analysis CSVs (the .eval logs are written either way)",
    )
    args = parser.parse_args()

    manifest_path = args.manifest or args.suite
    if args.manifest:
        runs = [load_run_manifest(args.manifest)]
    else:
        runs = load_suite_manifest(args.suite)

    log_base = runs[0][0].log_dir or "./logs"
    batch_dir = _setup_batch_dir(args.name, log_base)
    shutil.copy(manifest_path, Path(batch_dir) / Path(manifest_path).name)

    total_tasks = 0
    for config, params_list in runs:
        if args.limit is not None:  # CLI override wins over the manifest's limit
            config.limit = args.limit
        tasks = [
            build_task(config, params, name=_task_label(config, params))
            for params in params_list
        ]
        total_tasks += len(tasks)
        _run(tasks, config, batch_dir)

    print(f"\nEvaluation complete: {total_tasks} task log(s) in {batch_dir}")

    if not args.no_csv:
        _extract_csvs(batch_dir)


if __name__ == "__main__":
    main()
