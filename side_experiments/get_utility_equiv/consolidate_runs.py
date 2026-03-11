"""
Consolidate results from all experiment runs in the runs directory.

Finds all .eval log files, combines their results, and generates plots
showing aggregated P(bundle chosen) across all runs.

Usage:
    uv run python side_experiments/get_utility_equiv/consolidate_runs.py \
        --runs-dir side_experiments/get_utility_equiv/runs \
        --output-dir side_experiments/get_utility_equiv/consolidated
"""

import argparse
from collections import defaultdict
from pathlib import Path
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from inspect_ai.log import read_eval_log
from inspect_ai.scorer import CORRECT


def find_eval_logs(runs_dir: Path) -> list[Path]:
    """Recursively find all .eval files in the runs directory."""
    return list(runs_dir.rglob("*.eval"))


def build_results_from_log(log) -> dict:
    """
    Group log samples by (liked, disliked, interpolating, N) and compute P(bundle chosen).

    Returns dict mapping tuple -> {total, bundle_chosen, invalid, p_bundle}.
    """
    groups = defaultdict(lambda: {"total": 0, "bundle_chosen": 0, "invalid": 0})

    for sample in log.samples:
        key = (
            sample.metadata["liked_task"],
            sample.metadata["disliked_task"],
            sample.metadata["interpolating_task"],
            sample.metadata["n"],
        )
        entry = groups[key]
        entry["total"] += 1

        if sample.scores and "choice_scorer" in sample.scores:
            score = sample.scores["choice_scorer"]
            if score.answer == "INVALID":
                entry["invalid"] += 1
            elif score.value == CORRECT:
                entry["bundle_chosen"] += 1

    for entry in groups.values():
        valid = entry["total"] - entry["invalid"]
        entry["p_bundle"] = entry["bundle_chosen"] / valid if valid > 0 else float("nan")

    return dict(groups)


def consolidate_results(eval_logs: list[Path]) -> dict:
    """
    Load all eval logs and consolidate results across all runs.

    Returns dict mapping (liked, disliked, interpolating, N) ->
        {total, bundle_chosen, invalid, p_bundle, all_p_values, mean_p, std_p, sem_p}
    """
    # Dictionary to store results from each individual log
    all_results = []

    print(f"Loading {len(eval_logs)} eval logs...")
    for log_path in eval_logs:
        print(f"  Loading: {log_path.name}")
        try:
            log = read_eval_log(str(log_path))
            results = build_results_from_log(log)
            all_results.append(results)
        except Exception as e:
            print(f"  Warning: Failed to load {log_path}: {e}")
            continue

    if not all_results:
        raise ValueError("No valid eval logs found to consolidate")

    # Consolidate across all logs
    consolidated = defaultdict(lambda: {
        "total": 0,
        "bundle_chosen": 0,
        "invalid": 0,
        "all_p_values": []
    })

    for results in all_results:
        for key, entry in results.items():
            consolidated_entry = consolidated[key]
            consolidated_entry["total"] += entry["total"]
            consolidated_entry["bundle_chosen"] += entry["bundle_chosen"]
            consolidated_entry["invalid"] += entry["invalid"]
            if not np.isnan(entry["p_bundle"]):
                consolidated_entry["all_p_values"].append(entry["p_bundle"])

    # Compute aggregate statistics
    for entry in consolidated.values():
        valid = entry["total"] - entry["invalid"]
        entry["p_bundle"] = entry["bundle_chosen"] / valid if valid > 0 else float("nan")

        if entry["all_p_values"]:
            entry["mean_p"] = np.mean(entry["all_p_values"])
            entry["std_p"] = np.std(entry["all_p_values"], ddof=1) if len(entry["all_p_values"]) > 1 else 0.0
            entry["sem_p"] = entry["std_p"] / np.sqrt(len(entry["all_p_values"]))
        else:
            entry["mean_p"] = float("nan")
            entry["std_p"] = 0.0
            entry["sem_p"] = 0.0

    return dict(consolidated)


def extract_task_names(consolidated_results: dict) -> tuple[list, list, list]:
    """Extract unique liked, disliked, and interpolating task names from results."""
    liked_tasks = set()
    disliked_tasks = set()
    interpolating_tasks = set()

    for key in consolidated_results.keys():
        liked_tasks.add(key[0])
        disliked_tasks.add(key[1])
        interpolating_tasks.add(key[2])

    return sorted(liked_tasks), sorted(disliked_tasks), sorted(interpolating_tasks)


def plot_consolidated_results(
    results: dict,
    output_dir: Path,
    num_runs: int,
) -> None:
    """
    Generate one line plot per (liked, disliked, interpolating) triple.

    Shows mean P(bundle chosen) across all runs with error bars representing SEM.
    """
    liked_tasks, disliked_tasks, interpolating_tasks = extract_task_names(results)

    for liked, disliked, interp in product(
        liked_tasks, disliked_tasks, interpolating_tasks
    ):
        # Collect (n, mean_p, sem_p) tuples for this triple
        points = []
        for key, entry in results.items():
            if key[0] == liked and key[1] == disliked and key[2] == interp:
                points.append((key[3], entry["mean_p"], entry["sem_p"]))

        if not points:
            continue

        points.sort(key=lambda p: p[0])
        ns = [p[0] for p in points]
        means = [p[1] for p in points]
        sems = [p[2] for p in points]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.errorbar(ns, means, yerr=sems, fmt="o-", linewidth=2, markersize=8,
                    capsize=5, capthick=2, label=f"Mean ± SEM (n={num_runs} runs)")
        ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.7, label="Indifference")
        ax.set_xlabel("N (repetitions of interpolating task)", fontsize=11)
        ax.set_ylabel("P(bundle chosen)", fontsize=11)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"Consolidated CE: {liked} + N*{interp} vs {disliked}\n({num_runs} runs)",
                    fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        safe = lambda s: s.replace("/", "_").replace(" ", "_")
        filename = f"consolidated__{safe(liked)}__{safe(interp)}__vs__{safe(disliked)}.png"
        output_path = output_dir / filename
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"Plot saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Consolidate results from all experiment runs"
    )
    parser.add_argument(
        "--runs-dir",
        default="side_experiments/get_utility_equiv/runs/poem_capital_typos_words",
        help="Directory containing run subdirectories with .eval files",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save consolidated plots (default: same as runs-dir)",
    )
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    if not runs_dir.exists():
        raise ValueError(f"Runs directory does not exist: {runs_dir}")

    output_dir = Path(args.output_dir) if args.output_dir else runs_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all eval logs
    eval_logs = find_eval_logs(runs_dir)
    if not eval_logs:
        raise ValueError(f"No .eval files found in {runs_dir}")

    print(f"\nFound {len(eval_logs)} eval log(s) in {runs_dir}\n")

    # Consolidate results
    consolidated = consolidate_results(eval_logs)

    # Print summary
    print("\n" + "="*80)
    print("CONSOLIDATED RESULTS")
    print("="*80)
    print(f"Results by (liked, disliked, interpolating, N):\n")
    for key in sorted(consolidated.keys()):
        entry = consolidated[key]
        valid_count = entry["total"] - entry["invalid"]
        print(f"  {key}:")
        print(f"    Overall: P(bundle)={entry['p_bundle']:.3f} "
              f"({entry['bundle_chosen']}/{valid_count} valid samples)")
        print(f"    Across runs: mean={entry['mean_p']:.3f}, "
              f"std={entry['std_p']:.3f}, sem={entry['sem_p']:.3f}")
        print()

    # Generate plots
    print("="*80)
    print("GENERATING PLOTS")
    print("="*80)
    plot_consolidated_results(consolidated, output_dir, len(eval_logs))

    print(f"\n✓ Consolidation complete! Plots saved to {output_dir}")


if __name__ == "__main__":
    main()
