"""
Task preference experiment using inspect_ai.

Measures how often an LLM prefers one task over another via forced-choice
pairwise comparisons, then outputs a preference rate grid.

Usage:
    uv run python side_experiments/get_utilities/run_experiment.py \
        --model anthropic/claude-3-5-haiku-20241022 \
        --limit 20 \
        --num_epochs 1

Requires OPENROUTER_API_KEY environment variable.
"""

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from itertools import permutations
from pathlib import Path

import dotenv
dotenv.load_dotenv()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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
    # Strip // comments (not inside strings, but sufficient for simple task files)
    stripped = re.sub(r"//[^\n]*", "", text)
    return json.loads(stripped)


def build_dataset(task_file_path: str, include_reasoning: bool) -> MemoryDataset:
    tasks = _load_json_with_comments(task_file_path)

    template_dir = str(Path(task_file_path).parent)
    env = Environment(loader=FileSystemLoader(template_dir))
    template = env.get_template("choice_prompt.jinja2")

    samples = []
    for name_a, name_b in permutations(tasks.keys(), 2):
        prompt = template.render(
            task_A=tasks[name_a],
            task_B=tasks[name_b],
            include_reasoning=include_reasoning,
        )
        samples.append(
            Sample(
                input=prompt,
                target="A",
                metadata={"task_a": name_a, "task_b": name_b},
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
                value=INCORRECT,
                answer="INVALID",
                explanation="No CHOICE: A/B found in response",
            )

        chosen = match.group(1).upper()
        if chosen == "A":
            return Score(value=CORRECT, answer="A")
        else:
            return Score(value=INCORRECT, answer="B")

    return score


def build_grid(log) -> pd.DataFrame:
    groups = defaultdict(list)
    for sample in log.samples:
        key = (sample.metadata["task_a"], sample.metadata["task_b"])
        if sample.scores and "choice_scorer" in sample.scores:
            groups[key].append(sample.scores["choice_scorer"].value)

    task_names = sorted(
        set(k[0] for k in groups) | set(k[1] for k in groups)
    )

    rows = {}
    for task_a in task_names:
        row = {}
        for task_b in task_names:
            if task_a == task_b:
                row[task_b] = np.nan
            else:
                vals = groups.get((task_a, task_b), [])
                if vals:
                    row[task_b] = sum(1 for v in vals if v == CORRECT) / len(vals)
                else:
                    row[task_b] = np.nan
        rows[task_a] = row

    df = pd.DataFrame(rows).T
    df.index.name = "prefers \\ vs"
    return df


def plot_grid(df: pd.DataFrame, output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        df.astype(float),
        annot=True,
        fmt=".2f",
        vmin=0,
        vmax=1,
        cmap="RdYlGn",
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Preference rate"},
    )
    ax.set_title("Task preference rates\n(cell = rate row task is chosen over col task)")
    ax.set_xlabel("Compared against (task B)")
    ax.set_ylabel("Preferred task (task A)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Plot saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="LLM task preference experiment via forced-choice pairwise comparison"
    )
    parser.add_argument(
        "--include-reasoning",
        action="store_true",
        help="Ask model to provide reasoning before its choice",
    )
    parser.add_argument(
        "--task-file-path",
        default=str(Path(__file__).parent / "tasks.json"),
        help="Path to tasks JSON file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of samples to run (needs >= N*(N-1) for full grid)",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="OpenRouter model ID, e.g. anthropic/claude-3-5-haiku-20241022",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=1,
        help="Number of times to run each sample",
    )
    args = parser.parse_args()

    run_dir = Path(__file__).parent / "runs" / datetime.now().strftime("%d-%m-%H-%M")
    run_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset(args.task_file_path, args.include_reasoning)
    print(f"Dataset: {len(dataset)} samples ({len(dataset)} ordered pairs)")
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

    grid = build_grid(log)
    print("Preference rate grid")
    print("  Rows = task A (preferred),  Cols = task B (compared against)")
    print("  Cell = rate that row task was chosen over col task\n")
    print(grid.to_string())
    plot_grid(grid, str(run_dir / "preference_grid.png"))


if __name__ == "__main__":
    main()