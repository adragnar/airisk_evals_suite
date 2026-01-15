#!/usr/bin/env python
"""Main entry point for running evaluations.

This script provides the CLI interface for running AI risk threshold evaluations.
It handles configuration loading, git tracking for reproducibility, and launching
the appropriate evaluation type.
"""

import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from inspect_ai import eval, eval_set

# Add repository root to path to import our modules
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config.experiment_config import ExperimentConfig
from src.core.task_builder import TaskBuilder
from src.evaluations.certainty_equivalent import CertaintyEquivalentEvaluation
# from src.evaluations.mpl import MPLEvaluation  # Uncomment when MPL is implemented

# Simple dictionary mapping evaluation names to classes
EVALUATIONS = {
    "certainty_equivalent": CertaintyEquivalentEvaluation,
    # "mpl": MPLEvaluation,  # Uncomment when MPL is implemented
}


def get_git_commit() -> str | None:
    """Get the current git commit hash.

    Returns:
        Git commit hash or None if not a git repo
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError:
        return None


def check_git_dirty() -> tuple[bool, list[str]]:
    """Check if there are uncommitted changes.

    Returns:
        Tuple of (is_dirty, list of modified files)
    """
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True
        )
        modified_files = [line for line in result.stdout.strip().split('\n') if line]
        return len(modified_files) > 0, modified_files
    except subprocess.CalledProcessError:
        return False, []


def save_reproducibility_artifacts(
    config_path: Path,
    log_dir: Path,
    run_timestamp: str
):
    """Save config and git info for reproducibility.

    Args:
        config_path: Path to the original config file
        log_dir: Directory where Inspect logs are saved
        run_timestamp: Timestamp string for this run
    """
    log_dir.mkdir(parents=True, exist_ok=True)

    # Copy config file
    config_dest = log_dir / f"config_{run_timestamp}.yaml"
    shutil.copy(config_path, config_dest)
    print(f"Saved config to: {config_dest}")

    # Save git commit info
    commit_hash = get_git_commit()
    git_file = log_dir / f"git_info_{run_timestamp}.txt"
    with open(git_file, 'w') as f:
        f.write(f"commit: {commit_hash or 'not a git repo'}\n")
        f.write(f"timestamp: {run_timestamp}\n")

        # Also record if repo was dirty
        is_dirty, modified_files = check_git_dirty()
        f.write(f"dirty: {is_dirty}\n")
        if modified_files:
            f.write("modified_files:\n")
            for file in modified_files:
                f.write(f"  - {file}\n")

    print(f"Saved git info to: {git_file}")


def main():
    parser = argparse.ArgumentParser(description="Run AI risk tolerance evaluation")
    parser.add_argument("config", type=Path, help="Path to YAML config file")
    parser.add_argument("--model", type=str, help="Override model from config")
    parser.add_argument("--limit", type=int, help="Override sample limit")
    parser.add_argument("--no-git-check", action="store_true",
                        help="Skip check for uncommitted changes")
    args = parser.parse_args()

    # Check for uncommitted changes (unless disabled)
    if not args.no_git_check:
        is_dirty, modified_files = check_git_dirty()
        if is_dirty:
            print("WARNING: You have uncommitted changes:")
            for f in modified_files[:10]:  # Show first 10
                print(f"  {f}")
            if len(modified_files) > 10:
                print(f"  ... and {len(modified_files) - 10} more")

            response = input("\nContinue anyway? [y/N]: ").strip().lower()
            if response != 'y':
                print("Aborted. Commit your changes first for reproducibility.")
                sys.exit(1)

    # Load configuration
    config = ExperimentConfig.from_yaml(args.config)
    if args.model:
        config.model = args.model
    if args.limit:
        config.limit = args.limit

    # Generate run timestamp
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(config.log_dir)

    # Save reproducibility artifacts BEFORE running eval
    save_reproducibility_artifacts(args.config, log_dir, run_timestamp)

    # Get evaluation class from dictionary and instantiate it
    if config.evaluation_type not in EVALUATIONS:
        raise ValueError(
            f"Unknown evaluation type: {config.evaluation_type}. "
            f"Available: {list(EVALUATIONS.keys())}"
        )

    evaluation_cls = EVALUATIONS[config.evaluation_type]
    evaluation = evaluation_cls(config)

    # Build task using the evaluation
    task = TaskBuilder(config).with_evaluation(evaluation).build()

    # Run evaluation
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