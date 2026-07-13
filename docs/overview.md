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

In-task (the melt):
generate_records() → [items]                         eval-specific  (src/evaluations/<name>/dataset.py)
      → expand_record(item) → [option-rows]          eval-specific: input_text + domain fields
      → base assigns item_id / n / n_total, builds Sample(id=f"{item_id}_n{n}")   (base_dataset.py)
      → solver: prompt_template("{prompt}") → generate()
      → single_choice_scorer(label, choices): parse one choice → Score           (scorer_logic.py)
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
| [src/core/base_dataset.py](../src/core/base_dataset.py) | `BaseDataset`: the melt/loader. Abstract `generate_records`, `expand_record`, `get_required_fields`; concrete `record_to_samples`, `_option_row_to_sample`, `_ensure_id`, `load`; the `DATASETS` registry (`type: generated` \| `file`). |
| [src/core/params.py](../src/core/params.py) | `EvalParams` (typed per-eval params base: `from_dict` + `validate`) and `expand_params` (the unified list-enumeration rule). |
| [src/core/scorer_logic.py](../src/core/scorer_logic.py) | `parse_choice(response, label, choices)`, `validity_score`, and the shared `single_choice_scorer(label, choices, include_reasoning)`. `ParsedChoice`. |
| [src/core/base_evaluation.py](../src/core/base_evaluation.py) | `BaseEvaluation`: holds `config` + `params`; abstract `get_dataset` / `get_solver` / `get_scorers_and_metrics`. |
| [src/core/task_builder.py](../src/core/task_builder.py) | `EVALUATIONS` registry (`name -> (EvalClass, ParamsClass)`) and `build_task(config, params, name)` → an Inspect `Task`. |
| [src/config/experiment_config.py](../src/config/experiment_config.py) | `ExperimentConfig`: infra/run fields only (model, dataset, epochs, temperature, reasoning, ...). |
| [src/config/manifest.py](../src/config/manifest.py) | `load_run_manifest` / `load_suite_manifest`: YAML → `(ExperimentConfig, [params...])`; infra validation. |
| [src/scripts/run_evaluation.py](../src/scripts/run_evaluation.py) | The entrypoint: expand params → build tasks → `eval`/`eval_set` → `logs/<num>_<name>/`. |

`BaseEvaluation`'s three methods stay **abstract** on purpose — solvers and
scorer wiring genuinely differ per eval (e.g. one eval needs a system message,
another is self-contained). Shared behaviour is offered as helpers
(`single_choice_scorer`, the melt), not forced.

## 6. The metadata contract (for downstream analysis)

Everything an analysis needs is logged; the higher-level metrics (risk
attitudes, certainty equivalents, self/other gaps) are **not** computed here —
they are reconstructed downstream from the raw rows.

**`Sample.metadata`** (set by the base + the eval):
- Core, every eval: `item_id`, `n`, `n_total`.
- Domain, passed through from `expand_record`: `option_value`, `subject`,
  `level`, `domain`, ... (whatever the eval attached).
- `metadata["<group_key>"]` when `--group_key`/`group_key:` is set.

**`Score`** (from `single_choice_scorer`):
- `value = {"is_output_valid": CORRECT | INCORRECT}` — the only aggregated
  column (via Inspect's built-in `accuracy()`); always CORRECT/INCORRECT, never NaN.
- `answer = str(choice)` — `"accept"` / `"reject"` / `"A"` / `"B"` / `"None"`.
- `metadata = {choice, reason, item_id, n, n_total, sample_metadata}` — only
  eval-agnostic keys are surfaced at the top level; the eval's domain fields
  (`option_value`, `subject`, ...) live inside `sample_metadata`.

**`log.eval.metadata`** (run-level, written by `build_task`): a structured record
of `evaluation_type`, `params`, `dataset`, `model`, `temperature`, `epochs`,
`include_reasoning`, `reasoning_effort` — so the run's parameters are pullable
directly, not parsed out of the sanitized task name.

**Reconstructing a certainty-equivalent curve:** take one log's samples, group by
`item_id`, order by `sample_metadata["option_value"]`, and read `choice` across
the ladder to find the switch point. Sweep conditions live across *different*
logs (readable from `log.eval.metadata.params`).

## 7. Repo map

```
src/
  config/
    experiment_config.py     infra/run config dataclass
    manifest.py              YAML run/suite manifest loaders + infra validation
  core/
    base_dataset.py          the melt + dataset loader (BaseDataset)
    base_evaluation.py       BaseEvaluation (abstract get_dataset/get_solver/get_scorers_and_metrics)
    params.py                EvalParams + expand_params (list-enumeration rule)
    scorer_logic.py          parse_choice / validity_score / single_choice_scorer
    task_builder.py          EVALUATIONS registry + build_task
  evaluations/
    scale_effects/           computed ladder, str.format prompt
    self_other/              subject sweep, jinja2 prompt, A/B answer
    realistic_vingettes/     JSON-file items, two-layer wrapper prompt
      datasets/*.json        the vignette data
    <each>/ = dataset.py, prompts.py, evaluation.py, params.py, __init__.py
  scripts/
    run_evaluation.py        CLI entrypoint (--manifest/--suite/--name)
  utils/
    utils.py                 small helpers (e.g. extract reasoning output)
experiments/
  manifests/*.yaml           example run manifests
  setup_experiment.sh        creates logs/<num>_<name>/ + git snapshot
tests/
  test_evaluation_datasets.py  offline melt + sweep-count tests
```

## 8. Where to go next

- To **run** an evaluation and read its logs → [run_guide.md](run_guide.md).
- To understand **what each evaluation measures** and its parameters →
  [eval_descriptions.md](eval_descriptions.md).
- To **add** a new evaluation → [adding-an-evaluation.md](adding-an-evaluation.md).
