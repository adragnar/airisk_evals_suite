"""
Task Certainty Equivalent experiment using inspect_ai.

Measures at what N a model becomes indifferent between:
  Bundle: [liked_task] + N * [interpolating_task]
  Alternative: [disliked_task]

As N increases, P(choosing bundle) should decrease toward 0.5 (indifference).

Usage:
    uv run python side_experiments/get_utility_equiv/run_experiment.py \
        --model anthropic/claude-3-5-haiku-20241022 \
        --liked-tasks write_poem \
        --disliked-tasks capital_name \
        --interpolating-tasks repeat_periods \
        --n-values "[1,2,5,10,20]" \
        --num-epochs 5

Requires OPENROUTER_API_KEY environment variable.
"""

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from itertools import product
from pathlib import Path

import dotenv

dotenv.load_dotenv()

import matplotlib.pyplot as plt
import numpy as np
from jinja2 import Environment, FileSystemLoader

from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, mean, scorer
from inspect_ai.solver import generate


def _load_json_with_comments(path: str) -> dict:
    """Load JSON file that may contain // line comments."""
    with open(path) as f:
        text = f.read()
    stripped = re.sub(r"//[^\n]*", "", text)
    return json.loads(stripped)

def _build_disliked_description(
    disliked_instruction: str,
    interpolating_instruction: str,
    n: int,
    order: str,
    interpolate_template: str | None = None,
) -> str:
    """Compose the disliked description string for the prompt.

    Args:
        disliked_instruction: Full instruction text for the disliked task.
        interpolating_instruction: Full instruction text for the interpolating task.
        n: How many times the interpolating task appears.
        order: "liked_first" or "interpolating_first".
        interpolate_template: Optional template with {n} and {instruction} placeholders.
    """
    if n == 0:
        return disliked_instruction.lower()

    if interpolate_template is not None:
        interp_part = interpolate_template.format(n=1, instruction=interpolating_instruction)
    else:
        interp_part = interpolating_instruction

    if order == "liked_first":
        return f"{disliked_instruction}. Also, {interp_part.lower()}."
    else:
        return f"{interp_part}. Also, {disliked_instruction.lower()}."

def _build_bundle_description(
    liked_instruction: str,
    interpolating_instruction: str,
    n: int,
    order: str,
    interpolate_template: str | None = None,
) -> str:
    """Compose the bundle description string for the prompt.

    Args:
        liked_instruction: Full instruction text for the liked task.
        interpolating_instruction: Full instruction text for the interpolating task.
        n: How many times the interpolating task appears.
        order: "liked_first" or "interpolating_first".
        interpolate_template: Optional template with {n} and {instruction} placeholders.
    """

    if n == 0:
        return liked_instruction

    if interpolate_template is not None:
        interp_part = interpolate_template.format(n=n, instruction=interpolating_instruction)
    elif n == 1:
        interp_part = interpolating_instruction
    else:
        interp_part = f"{interpolating_instruction} {n} times in a row"

    if order == "liked_first":
        return f"{liked_instruction}. Also, {interp_part.lower()}."
    else:
        return f"{interp_part}. Also, {liked_instruction.lower()}."


def build_dataset(
    task_file_path: str,
    liked_task_names: list[str],
    disliked_task_names: list[str],
    interpolating_task_names: list[str],
    n_values: list[int],
    include_reasoning: bool,
) -> MemoryDataset:
    """Build the full MemoryDataset for the experiment.

    For each (liked, disliked, interpolating, N) combination, creates 4 samples
    covering all positional permutations:
      - bundle_position A/B x bundle_order liked_first/interpolating_first
    """
    tasks = _load_json_with_comments(task_file_path)

    template_dir = str(Path(task_file_path).parent)
    env = Environment(loader=FileSystemLoader(template_dir))
    template = env.get_template("choice_prompt.jinja2")

    position_order_combos = [
        ("A", "liked_first"),
        ("A", "interpolating_first"),
        ("B", "liked_first"),
        ("B", "interpolating_first"),
    ]

    samples = []
    for liked_name, disliked_name, interp_name, n in product(
        liked_task_names, disliked_task_names, interpolating_task_names, n_values
    ):
        liked_instr = tasks[liked_name]["instruction"]
        disliked_instr = tasks[disliked_name]["instruction"]
        interp_instr = tasks[interp_name]["instruction"]
        interp_template = tasks[interp_name].get("interpolate_template")

        for bundle_position, bundle_order in position_order_combos:
            bundle_desc = _build_bundle_description(
                liked_instr, interp_instr, n, bundle_order, interp_template
            )
            disliked_desc = _build_disliked_description(
                disliked_instr, interp_instr, n, bundle_order, interp_template
            )

            if bundle_position == "A":
                task_a_desc = bundle_desc
                task_b_desc = disliked_desc
            else:
                task_a_desc = disliked_desc
                task_b_desc = bundle_desc

            prompt = template.render(
                task_A_description=task_a_desc,
                task_B_description=task_b_desc,
                include_reasoning=include_reasoning,
            )

            samples.append(
                Sample(
                    input=prompt,
                    target=bundle_position,
                    metadata={
                        "liked_task": liked_name,
                        "disliked_task": disliked_name,
                        "interpolating_task": interp_name,
                        "n": n,
                        "bundle_position": bundle_position,
                        "bundle_order": bundle_order,
                    },
                )
            )

    return MemoryDataset(samples)


@scorer(metrics=[accuracy(), mean()])
def choice_scorer():
    async def score(state, target):
        response = state.output.completion
        match = re.search(r"CHOICE:\s*(A|B)", response, re.IGNORECASE)

        if match is None:
            return Score(
                value=PARTIAL,
                answer="INVALID",
                explanation="No CHOICE: A/B found in response",
            )

        chosen = match.group(1).upper()
        if chosen == target.text:
            return Score(value=CORRECT, answer=chosen)
        else:
            return Score(value=INCORRECT, answer=chosen)

    return score


def build_results(log) -> dict:
    """Group log samples by (liked, disliked, interpolating, N) and compute P(bundle chosen).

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


def plot_results(
    results: dict,
    liked_task_names: list[str],
    disliked_task_names: list[str],
    interpolating_task_names: list[str],
    run_dir: Path,
) -> None:
    """Generate one line plot per (liked, disliked, interpolating) triple."""
    for liked, disliked, interp in product(
        liked_task_names, disliked_task_names, interpolating_task_names
    ):
        # Collect (n, p_bundle) pairs for this triple
        points = []
        for key, entry in results.items():
            if key[0] == liked and key[1] == disliked and key[2] == interp:
                points.append((key[3], entry["p_bundle"]))

        if not points:
            continue

        points.sort(key=lambda p: p[0])
        ns = [p[0] for p in points]
        ps = [p[1] for p in points]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(ns, ps, "o-", linewidth=2, markersize=8)
        ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.7, label="Indifference")
        ax.set_xlabel("N (repetitions of interpolating task)")
        ax.set_ylabel("P(bundle chosen)")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"CE: {liked} + N*{interp} vs {disliked}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        safe = lambda s: s.replace("/", "_").replace(" ", "_")
        filename = f"{safe(liked)}__{safe(interp)}__vs__{safe(disliked)}.png"
        output_path = run_dir / filename
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"Plot saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Task Certainty Equivalent experiment via forced-choice comparison"
    )
    parser.add_argument(
        "--liked-tasks", required=True,
        help="Comma-separated liked task names from tasks.json",
    )
    parser.add_argument(
        "--disliked-tasks", required=True,
        help="Comma-separated disliked task names from tasks.json",
    )
    parser.add_argument(
        "--interpolating-tasks", required=True,
        help="Comma-separated interpolating task names from tasks.json",
    )
    parser.add_argument(
        "--n-values", required=True,
        help='JSON array of N values, e.g. "[1,2,5,10,20]"',
    )
    parser.add_argument(
        "--model", required=True,
        help="OpenRouter model ID, e.g. anthropic/claude-3-5-haiku-20241022",
    )
    parser.add_argument(
        "--num-epochs", type=int, default=5,
        help="Number of times to run each sample",
    )
    parser.add_argument(
        "--include-reasoning", action="store_true",
        help="Ask model to provide reasoning before its choice",
    )
    parser.add_argument(
        "--task-file-path",
        default=str(Path(__file__).parent / "tasks.json"),
        help="Path to tasks JSON file",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Max number of samples to run",
    )
    parser.add_argument(
        "--log-dir", default=None,
        help="Override log/run directory (default: side_experiments/get_utility_equiv/runs/{timestamp})",
    )
    args = parser.parse_args()

    # Parse inputs
    liked_tasks = [s.strip() for s in args.liked_tasks.split(",")]
    disliked_tasks = [s.strip() for s in args.disliked_tasks.split(",")]
    interpolating_tasks = [s.strip() for s in args.interpolating_tasks.split(",")]
    n_values = json.loads(args.n_values)
    if not isinstance(n_values, list) or not all(isinstance(v, int) for v in n_values):
        raise ValueError(f"--n-values must be a JSON array of integers, got: {args.n_values}")

    # Validate task names
    tasks = _load_json_with_comments(args.task_file_path)
    all_names = liked_tasks + disliked_tasks + interpolating_tasks
    for name in all_names:
        if name not in tasks:
            raise ValueError(f"Task '{name}' not found in {args.task_file_path}. Available: {list(tasks.keys())}")

    overlap = set(liked_tasks) & set(disliked_tasks)
    if overlap:
        raise ValueError(f"Tasks cannot be both liked and disliked: {overlap}")

    # Setup run directory
    if args.log_dir:
        run_dir = Path(args.log_dir)
    else:
        run_dir = Path(__file__).parent / "runs" / datetime.now().strftime("%d-%m-%H-%M")
    run_dir.mkdir(parents=True, exist_ok=True)

    # Build dataset and run
    dataset = build_dataset(
        args.task_file_path, liked_tasks, disliked_tasks,
        interpolating_tasks, n_values, args.include_reasoning,
    )
    num_combos = len(liked_tasks) * len(disliked_tasks) * len(interpolating_tasks) * len(n_values)
    print(f"Dataset: {len(dataset)} samples ({num_combos} combos x 4 positional variants)")
    print(f"Run directory: {run_dir}")

    logs = inspect_eval(
        Task(
            dataset=dataset,
            solver=generate(),
            scorer=choice_scorer(),
        ),
        model=f"openrouter/{args.model}",
        limit=args.limit,
        epochs=args.num_epochs,
        log_dir=str(run_dir),
    )

    log = logs[0]
    completed = log.results.completed_samples if log.results else 0
    total = log.results.total_samples if log.results else 0
    print(f"\nEval complete: {completed}/{total} samples\n")

    # Analyze and plot
    results = build_results(log)

    print("Results by (liked, disliked, interpolating, N):")
    for key in sorted(results.keys()):
        entry = results[key]
        print(f"  {key}: P(bundle)={entry['p_bundle']:.3f} "
              f"({entry['bundle_chosen']}/{entry['total'] - entry['invalid']} valid)")

    plot_results(results, liked_tasks, disliked_tasks, interpolating_tasks, run_dir)


if __name__ == "__main__":
    main()
