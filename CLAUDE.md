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
- **The MPL contract** — every option-row of an MPL eval carries the full lottery
  (`sure_option`, `max_payoff`, `min_payoff`, `high_prob`, `low_prob`), validated
  by `MPLDataset`. This is what makes logs analysable without eval-specific code.
- **Polarity is declared, never inferred** — `chose_sure_scorer` records
  `is_chose_sure_option`, and each eval says which of its choices means "took the
  sure option". It is `accept` for `scale_effects` but **`reject`** for
  `realistic_vingettes` (there, accepting means deploying the change, i.e. taking
  the gamble). Getting this wrong silently inverts every risk measure.
- **Logs are self-describing, so analysis is generic** — the contract + declared
  polarity are what let `src/analysis/log_to_csv.py` flatten any MPL log to a CSV
  with **zero** eval-specific code. Keep it that way: if the extractor ever needs to
  know which eval it is reading, the fix belongs in the eval's dataset/scorer, not
  in a branch there. A row is `(item_id, n, epoch)`; a ladder — one certainty
  equivalent — is `(item_id, epoch)`, ordered by **`sure_option`, never `n`**.
  The CSV spells the terse core keys out (`n` → `level_ind`, `n_total` →
  `level_length`) but the *metadata* keys stay as they are — they are baked into
  every log already on disk, so renaming them at the source would orphan those logs.

The source of truth is [docs/overview.md](docs/overview.md),
[docs/run_guide.md](docs/run_guide.md),
[docs/csv_extraction.md](docs/csv_extraction.md),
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

# Re-extract the analysis CSVs (a run writes them automatically)
uv run python -m src.scripts.extract_csv --log-dir logs/<num>_<name>
```

## Where things live

- `src/core/` — `base_dataset.py` (the melt), `mpl_dataset.py` (`MPLDataset` + the
  lottery contract), `params.py` (`EvalParams` + `expand_params`), `scorer_logic.py`
  (`is_output_valid_scorer` + `chose_sure_scorer`), `base_evaluation.py`,
  `task_builder.py` (`EVALUATIONS` registry + `build_task`).
- `src/analysis/` — `log_to_csv.py` (`.eval` → tidy CSV, one row per option-row;
  the input to a certainty equivalent). Eval-agnostic by construction.
- `src/config/` — `experiment_config.py` (infra fields), `manifest.py` (YAML loaders).
- `src/evaluations/<name>/` — `params.py`, `prompts.py`, `dataset.py`, `evaluation.py`, `__init__.py`.
- `src/scripts/run_evaluation.py` — the entrypoint (also writes the CSVs; `--no-csv`
  to skip). `extract_csv.py` re-extracts them standalone.
- `experiments/manifests/*.yaml` — example run manifests.
- `tests/test_evaluation_datasets.py` — offline melt + sweep-count tests.
- `tests/test_mpl_contract.py` — the lottery contract + each eval satisfying it.
- `tests/test_scorer_logic.py` — the two scorers, incl. the polarity per eval.

## Adding an evaluation

Create `src/evaluations/<name>/` (the five files above), register `(EvalClass,
ParamsClass)` in `EVALUATIONS` in `src/core/task_builder.py`, and add a manifest.
An MPL eval must subclass `MPLDataset`, spread `mpl_fields(...)` into every
option-row, and declare its `sure_choice`. Full walkthrough:
[docs/adding-an-evaluation.md](docs/adding-an-evaluation.md).

## Environment variables

Create `.env` with the API keys you need:

```
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
```
