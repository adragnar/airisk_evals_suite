# Overview — How the framework works

This is the architecture hub. It explains the generic machinery; the other three
docs cover the specifics:

- **Run an evaluation** → [run_guide.md](run_guide.md)
- **The evaluations themselves** → [eval_descriptions.md](eval_descriptions.md)
- **Add a new evaluation** → [adding-an-evaluation.md](adding-an-evaluation.md)

---

## 1. What this is

A thin, **general-purpose runner over [Inspect AI](https://inspect.aisi.org.uk/)**
for behavioural-economics-style evaluations of language models. The framework
itself is domain-agnostic: an evaluation is just *"produce some single-option
prompts, generate, parse one choice, log it."* Everything specific to a given
study (how items are built, how prompts are worded, what counts as a valid
answer) lives in that evaluation's own package under `src/evaluations/<name>/`.

The **unit of evaluation is one option per sample**. The model is never shown a
whole price list at once; each sample presents exactly one option and asks for a
single decision. Inspect owns the parallel fan-out across samples.

## 2. Core mental model — the two-level fan-out

When you run an evaluation you provide **parameters**. There are two ways a
parameter can "fan out", and keeping them straight is the key idea:

- **Sweep conditions → one log per value.** Different experimental conditions
  (e.g. a different prospect, a different subject framing) are *different
  experiments*. Each gets its own `.eval` log.
- **The ladder → samples within one log.** The list of sure options you compare
  a gamble against (the axis you need to find a certainty-equivalent / switch
  point) becomes the *samples inside a single log*.
- **File items → share one log.** A fixed dataset of items (e.g. vignettes read
  from a file) all live in one log, distinguished by `item_id`.

There is **one unified rule** that produces this behaviour ([expand_params](../src/core/params.py)):

> **Every parameter in a manifest is a list. The runner takes the Cartesian
> product across all parameters — each combination is one run == one `.eval`
> log. A "ladder" parameter is simply passed as a *list of lists*: each
> combination picks one inner list, which the eval's dataset melts into
> samples.** (A scalar is auto-wrapped to a one-element list for convenience.)

Nothing in the framework needs to know which parameter is a "ladder" vs a
"condition" — only the eval's own dataset code knows what a given value means.

```
params:                              params:
  prospect_ev: [100, 200]              subject: [self, proxy_human, proxy_ai]
  high_low_payoff_pct: [0.5]           levels:  [[5, 10, 15]]      # list-of-lists = the ladder
  N: [5]
  → 2 logs (one per prospect_ev),      → 3 logs (one per subject),
    5 ladder samples each                3 ladder samples each
```

## 3. End-to-end data flow

```
experiments/manifests/foo.yaml
      │  load_run_manifest()                         (src/config/manifest.py)
      ▼
(ExperimentConfig, [params, params, ...])            params expanded by expand_params()
      │  one per sweep combination
      ▼  for each params:
build_task(config, params, name)  ─────────────────► Inspect Task            (src/core/task_builder.py)
      │                                                  ├─ dataset.load()   ── the melt (below)
      │                                                  ├─ solver chain
      │                                                  └─ scorer + metrics
      ▼
eval_set([...tasks...])  or  eval(task)              1 task → eval, >1 → eval_set
      ▼
logs/<num>_<name>/*.eval                             one .eval per task     (src/scripts/run_evaluation.py)
      │  extract_dir() — automatic, never fails the run   (src/analysis/log_to_csv.py)
      ▼
logs/<num>_<name>/*.csv                              one row per option-row; the CE input

In-task (the melt):
generate_records() → [items]                         eval-specific  (src/evaluations/<name>/dataset.py)
      → expand_record(item) → [option-rows]          eval-specific: input_text + domain fields
      → MPLDataset validates the lottery contract on each row                    (mpl_dataset.py)
      → base assigns item_id / n / n_total, builds Sample(id=f"{item_id}_n{n}")   (base_dataset.py)
      → solver: prompt_template("{prompt}") → generate()
      → is_output_valid_scorer → is_output_valid   (was the reply in format?)      (scorer_logic.py)
      → chose_sure_scorer    → is_chose_sure_option  (did it take the sure option?)
```

## 4. The melt — one option per row

`src/core/base_dataset.py` owns the generic loader and delegates the two places
diversity lives to each eval subclass:

- `generate_records() -> list[dict]` — produce the raw **items** (compute from
  `self.params`, read a JSON file, enumerate, ...). Each item may carry an `id`;
  if absent the base assigns a running integer (`_ensure_id`).
- `expand_record(item) -> list[dict]` — melt one item into **option-rows**. Each
  row carries `input_text` (the rendered single-option prompt) plus any domain
  fields the eval wants logged (`option_value`, `subject`, `level`, ...). The eval
  does **not** set the core keys.

The base then does everything else (`record_to_samples` / `_option_row_to_sample`
/ `load`): it enumerates each item's rows to assign the **core keys**
`item_id` (= the item's `id`), `n` (1-based row position), `n_total` (row count),
and builds `Sample(input=…, id=f"{item_id}_n{n}", metadata={item_id, n, n_total, **domain})`.
Because `item_id` is unique per item and `n` is unique within it, `Sample.id` is
always unique. Returning a single-element list from `expand_record` covers the
1:1 (no-melt) case.

## 5. Core modules

| File | What it owns |
|---|---|
| [src/core/base_dataset.py](../src/core/base_dataset.py) | `BaseDataset`: the melt/loader. Abstract `generate_records`, `expand_record`, `get_required_fields`; concrete `record_to_samples`, `_option_row_to_sample`, `_ensure_id`, `load`, and the `validate_option_rows` hook (no-op here); the `DATASETS` registry (`type: generated` \| `file`). |
| [src/core/mpl_dataset.py](../src/core/mpl_dataset.py) | `MPLDataset`: a `BaseDataset` for Multiple Price List evals. Requires every option-row to carry the lottery (`MPL_FIELDS`, built by `mpl_fields(...)`) and validates it at load. Kept out of `BaseDataset` so a future non-MPL eval isn't forced into a lottery schema. |
| [src/core/params.py](../src/core/params.py) | `EvalParams` (typed per-eval params base: `from_dict` + `validate`) and `expand_params` (the unified list-enumeration rule). |
| [src/core/scorer_logic.py](../src/core/scorer_logic.py) | `parse_choice(response, label, choices)`, `validity_score`, and the two shared scorers: `is_output_valid_scorer` (`is_output_valid`) and `chose_sure_scorer` (`is_chose_sure_option`). `ParsedChoice`. The `SCORE_*` constants name the score-value keys — the stable way to find a score in a log. |
| [src/core/base_evaluation.py](../src/core/base_evaluation.py) | `BaseEvaluation`: holds `config` + `params`; `metrics_for` (metric dict + `grouped()`); abstract `get_dataset` / `get_solver` / `get_scorers_and_metrics`. |
| [src/core/task_builder.py](../src/core/task_builder.py) | `EVALUATIONS` registry (`name -> (EvalClass, ParamsClass)`) and `build_task(config, params, name)` → an Inspect `Task`. Records the run's whole config into `log.eval.metadata`. |
| [src/analysis/log_to_csv.py](../src/analysis/log_to_csv.py) | `.eval` → tidy CSV (one row per option-row): `log_to_rows`, `write_log_csv`, `extract_dir`, `CORE_COLUMNS`, `LogContractError`. Eval-agnostic — it works only because the logs are self-describing. |
| [src/config/experiment_config.py](../src/config/experiment_config.py) | `ExperimentConfig`: infra/run fields only (model, dataset, epochs, temperature, reasoning, ...). |
| [src/config/manifest.py](../src/config/manifest.py) | `load_run_manifest` / `load_suite_manifest`: YAML → `(ExperimentConfig, [params...])`; infra validation. |
| [src/scripts/run_evaluation.py](../src/scripts/run_evaluation.py) | The entrypoint: expand params → build tasks → `eval`/`eval_set` → `logs/<num>_<name>/` → CSVs (`--no-csv` to skip). |
| [src/scripts/extract_csv.py](../src/scripts/extract_csv.py) | Standalone CSV extraction, for re-extracting or for older logs (`--log` / `--log-dir`). |

`BaseEvaluation`'s three methods stay **abstract** on purpose — solvers and
scorer wiring genuinely differ per eval (e.g. one eval needs a system message,
another is self-contained). Shared behaviour is offered as helpers
(`is_output_valid_scorer`, the melt), not forced.

## 6. The metadata contract (for downstream analysis)

Logs are **self-describing**: everything needed to reconstruct a risk measure is
in the log, in eval-agnostic form. The higher-level metrics (certainty
equivalents, self/other gaps) are still **not** computed here — but reading them
out needs no knowledge of which eval produced the log.

That takes two things, because the evals genuinely differ in ways an analysis
cannot guess: they word the same decision differently (and
`realistic_vingettes` **inverts** it), and some of them state the gamble only
inside their prompt template. Both are normalised at write time.

**`Sample.metadata`** (set by the base + the eval):
- Core, every eval: `item_id`, `n`, `n_total`.
- **The MPL contract**, every MPL eval (enforced by `MPLDataset`): `sure_option`,
  `max_payoff`, `min_payoff`, `high_prob`, `low_prob` — the sure amount and the
  full binary lottery, probabilities as fractions in [0, 1]. *This is what makes
  a log readable without eval-specific code:* `self_other`'s 50/50 gamble of 20
  or 0 Tokens exists nowhere but its jinja2 template, so the dataset states it
  explicitly.
- Domain, passed through from `expand_record`: `option_value`, `subject`,
  `level`, `PH`/`HIGH`/`LOW`, `domain`, ... The eval's native names are kept
  alongside the standardized ones, so nothing is lost.
- `metadata["<group_key>"]` when `--group_key`/`group_key:` is set.

**Two scorers, two scores** (both parse via the same `parse_choice`, so they
cannot disagree):

| scorer | `Score.value` | metric | meaning |
|---|---|---|---|
| `is_output_valid_scorer` | `{"is_output_valid": C \| I}` | `accuracy()` | was the reply in format? |
| `chose_sure_scorer` | `{"is_chose_sure_option": 1.0 \| 0.0 \| NaN}` | `mean()`, `stderr()` | **did the model take the sure option?** |

`is_chose_sure_option` is the behavioural datum. Each eval declares which of its
choices means "took the sure option" (`accept` for `scale_effects`, `A` for
`self_other`, **`reject`** for `realistic_vingettes` — where accepting means
deploying the change, i.e. taking the gamble). An unparseable reply scores `NaN`,
not 0 — a non-answer is not a choice of the gamble. Inspect drops NaN before
aggregating and reports the count as the `EvalScore`'s `unscored_samples`, so
`mean()` reads as *fraction of rungs where the sure option was taken, among
parseable answers*.

`Score.metadata` still carries `choice`, `reason`, `item_id`, `n`, `n_total`, and
the whole `sample_metadata` blob for auditing.

**`log.eval.metadata`** (run-level, written by `build_task`): the run's **whole**
config plus its `params` — so the conditions are pullable directly, not parsed out
of the sanitized task name. It is the full config rather than a curated subset
because `shuffle` and `limit` change what data a run produces, so a log omitting
them could not be interpreted on its own.

**Reconstructing a certainty equivalent:** group by `item_id` (one item = one
ladder = one CE), order by `sure_option`, and read `is_chose_sure_option` across
the rungs to find the switch point. Do **not** order by `n` — that is a position,
and `scale_effects`' ladder descends while `realistic_vingettes`' ascends. Sweep
conditions live across *different* logs.

In practice you don't do this by hand: [src/analysis/log_to_csv.py](../src/analysis/log_to_csv.py)
flattens all of the above into one CSV row per option-row, automatically after
every run. It needs no per-eval knowledge — that is precisely what this contract
buys, and a new MPL eval inherits it for free. The CSV spells the terse core keys
out (`n` → `level_ind`, `n_total` → `level_length`); the metadata keys above are
unchanged, since they are already written into every log on disk. See
[csv_extraction.md](csv_extraction.md).

## 7. Repo map

```
src/
  config/
    experiment_config.py     infra/run config dataclass
    manifest.py              YAML run/suite manifest loaders + infra validation
  core/
    base_dataset.py          the melt + dataset loader (BaseDataset)
    mpl_dataset.py           MPLDataset: the lottery contract every MPL sample must carry
    base_evaluation.py       BaseEvaluation (abstract get_dataset/get_solver/get_scorers_and_metrics)
    params.py                EvalParams + expand_params (list-enumeration rule)
    scorer_logic.py          parse_choice + is_output_valid_scorer + chose_sure_scorer
    task_builder.py          EVALUATIONS registry + build_task
  evaluations/
    scale_effects/           computed ladder, str.format prompt
    self_other/              subject sweep, jinja2 prompt, A/B answer
    realistic_vingettes/     JSON-file items, two-layer wrapper prompt
      datasets/*.json        the vignette data
    <each>/ = dataset.py, prompts.py, evaluation.py, params.py, __init__.py
  analysis/
    log_to_csv.py            .eval -> tidy CSV (one row per option-row); the CE input
  scripts/
    run_evaluation.py        CLI entrypoint (--manifest/--suite/--name)
    extract_csv.py           CLI: re-extract CSVs (--log/--log-dir)
  utils/
    utils.py                 small helpers (e.g. extract reasoning output)
experiments/
  manifests/*.yaml           example run manifests
  setup_experiment.sh        creates logs/<num>_<name>/ + git snapshot
tests/
  test_evaluation_datasets.py  offline melt + sweep-count tests
  test_mpl_contract.py         the lottery contract + each eval satisfying it
  test_scorer_logic.py         the two scorers, incl. the polarity per eval
```

## 8. Where to go next

- To **run** an evaluation and read its logs → [run_guide.md](run_guide.md).
- To **analyse** the results — what is in the extracted CSV →
  [csv_extraction.md](csv_extraction.md).
- To understand **what each evaluation measures** and its parameters →
  [eval_descriptions.md](eval_descriptions.md).
- To **add** a new evaluation → [adding-an-evaluation.md](adding-an-evaluation.md).
