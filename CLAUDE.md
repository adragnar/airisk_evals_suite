# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

A thin, general-purpose runner over Inspect AI for behavioural-economics-style
LM evaluations. The **unit of evaluation is one option per sample**. The dataset
loader is eval-agnostic: each evaluation lives in `src/evaluations/<name>/` and
plugs into a fixed contract; core files rarely change.

**Mental model (read before editing):**
- The **melt** — an eval's `generate_records()` produces *items*; `expand_record()`
  melts each item into *option-rows* (one per sure option). The base assigns the
  core keys `item_id`/`n`/`n_total` and builds `Sample.id = f"{item_id}_n{n}"`.
- **Sweep vs ladder** — every manifest param is a list; the runner Cartesian-
  expands them, and **each combination is one `.eval` log**. A *ladder* param
  (the sure options that become samples) is passed as a **list of lists**. File
  items (e.g. vignettes) share one log, keyed by `item_id`.

The source of truth is [docs/overview.md](docs/overview.md),
[docs/run_guide.md](docs/run_guide.md),
[docs/eval_descriptions.md](docs/eval_descriptions.md), and
[docs/adding-an-evaluation.md](docs/adding-an-evaluation.md).

## Dependency management with uv

This project uses `uv`. **ALL Python commands must run through `uv run`** so
dependencies resolve. This applies to pytest too. `pytest` is not a declared
dependency — run it with `uv run --with pytest ...`.

```bash
uv sync
```

## Key commands

```bash
# Run an evaluation from a manifest (>1 sweep combination -> one eval_set)
uv run python -m src.scripts.run_evaluation \
  --manifest experiments/manifests/scale_effects_baseline.yaml --name my_run

# A suite of runs
uv run python -m src.scripts.run_evaluation --suite experiments/manifests/<suite>.yaml --name my_sweep

# Offline tests
uv run --with pytest python -m pytest tests/

# View logs
uv run inspect view --log-dir logs/<num>_<name>
```

## Where things live

- `src/core/` — `base_dataset.py` (the melt), `params.py` (`EvalParams` + `expand_params`),
  `scorer_logic.py` (`single_choice_scorer`), `base_evaluation.py`,
  `task_builder.py` (`EVALUATIONS` registry + `build_task`).
- `src/config/` — `experiment_config.py` (infra fields), `manifest.py` (YAML loaders).
- `src/evaluations/<name>/` — `params.py`, `prompts.py`, `dataset.py`, `evaluation.py`, `__init__.py`.
- `src/scripts/run_evaluation.py` — the entrypoint.
- `experiments/manifests/*.yaml` — example run manifests.
- `tests/test_evaluation_datasets.py` — offline melt + sweep-count tests.

## Adding an evaluation

Create `src/evaluations/<name>/` (the five files above), register `(EvalClass,
ParamsClass)` in `EVALUATIONS` in `src/core/task_builder.py`, and add a manifest.
Full walkthrough: [docs/adding-an-evaluation.md](docs/adding-an-evaluation.md).

## Environment variables

Create `.env` with the API keys you need:

```
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
```
