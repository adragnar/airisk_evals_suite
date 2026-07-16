# CSV Extraction — from `.eval` log to analysis rows

What is in the extracted CSV, and how it gets there. For the big picture see
[overview.md](overview.md); for how to run an evaluation see
[run_guide.md](run_guide.md).

---

## 1. The full picture

A run writes one `.eval` log per task into `logs/<num>_<name>/`. Each log is then
flattened into one **`.csv` beside it**, automatically:

```bash
# Automatic — every run writes the CSVs (pass --no-csv to skip)
uv run python -m src.scripts.run_evaluation --manifest <manifest>.yaml --name my_run

# Standalone — re-extract, or extract an older log
uv run python -m src.scripts.extract_csv --log logs/<num>_<name>/<file>.eval
```

**One row = one option-row** — A single rung of a single ladder, i.e. one decision
the model made. A **ladder** is `(item_id, epoch)`: the set of rungs whose switch
point is one **certainty equivalent**. A row is `(item_id, level_ind, epoch)`.

The epochs is the number of times the model played the ladder. The item_id is the particular sample from the dataset that the model was given (e.g the prompt variation). This gives you a full ladder - which are individuated by different "sure_option" values (or level_inds).

The extractor ([src/analysis/log_to_csv.py](../src/analysis/log_to_csv.py)) contains
**no eval-specific code**, and must stay that way. A new MPL evaluation therefore gets extraction for free

A log becomes a CSV only if it **finished** (`status == "success"`) and carries the
MPL contract. Anything else is skipped with a printed reason rather than
half-extracted, so a cancelled run or a pre-contract log can never quietly
contribute rows to an analysis.

## 2. Guaranteed columns

These **13 are always present**, in this order, for every evaluation
(`log_file` plus `CORE_COLUMNS` in
[log_to_csv.py](../src/analysis/log_to_csv.py)):

| column | description |
|---|---|
| `log_file` | Path to the `.eval` this row came from. The filename also encodes the batch dir, the task name, and the task id. |
| `item_id` | Which particular sample from the dataset was used. E.g different prompt variations, or different vignettes in "realistic_vingettes". |
| `level_ind` | The level's 1-based index in the levels. A **position, not a value** — the amount offered is `sure_option`. |
| `level_length` | How many levels the complete set of levels has. |
| `levels` | The whole list of levels, JSON-encoded and repeated on each of its rows. In melt order, so `levels[level_ind - 1] == sure_option`. Lists the rungs actually present. |
| `epoch` | Replicate number. Each epoch replays the whole lset of levels, so each is an independent CE. |
| `sure_option` | The guaranteed amount offered at this level.  |
| `max_payoff` | The lottery's upside payoff. |
| `min_payoff` | The lottery's downside payoff. |
| `high_prob` | Probability of `max_payoff`, as a fraction in [0, 1]. |
| `low_prob` | Probability of `min_payoff`, as a fraction in [0, 1]. Sums to 1 with `high_prob`. |
| `is_output_valid` | `1` if a valid choice was parsed, `0` if the reply was unparseable. Empty if the sample errored outright and has no scores at all. |
| `is_chose_sure_option` | The behavioural result: `1` took the sure option, `0` took the gamble. **Empty — never `0` — if unparseable**, so a non-answer is excluded from the mean rather than counted as choosing the gamble. |

## 3. Run conditions

The columns before `item_id` describe **the run that produced these rows**,
flattened from `log.eval.metadata`. They come in two kinds: the **infra fields**,
which are the same for every evaluation, and the **`param_*` fields**, which are
specific to the one that ran.

### 3a. Infra fields — the same in every manifest

These 14 are `ExperimentConfig`
([experiment_config.py](../src/config/experiment_config.py)), recorded whole. A
manifest need only state three of them — `eval`, `model`, `dataset` — and the rest
take defaults; but **all 14 are recorded either way**, so the CSV shows the value
that was actually in force, not just the ones you typed.

| column | description |
|---|---|
| `evaluation_type` | Which evaluation ran. The manifest spells this `eval:`. |
| `model` | The model that ran *this* log — not the manifest's list, on a multi-model run. |
| `dataset` | Dataset name, from that eval's `DATASETS` registry. |
| `temperature` | Generation temperature. |
| `max_connections` | Max parallel model connections. |
| `group_key` | Metadata keys the metrics were grouped by, or empty. |
| `shuffle` | Whether the dataset was shuffled. |
| `limit` | Cap on samples per task, or empty. |
| `epochs` | How many epochs were **configured** — distinct from `epoch`, which is this row's replicate. |
| `retry_attempts` | `eval_set` retry attempts. |
| `log_dir` | The *base* log dir (`./logs`); the batch dir is in `log_file`. |
| `include_reasoning` | `none`, `assistant_cot`, or `reasoning`. |
| `reasoning_effort` | `low` / `medium` / `high`, or empty. |
| `reasoning_tokens` | Token budget **derived** from `reasoning_effort` — it has no manifest key of its own. |

For their defaults and how to set them, see
[run_guide.md §3](run_guide.md#3-manifest-anatomy).

### 3b. `param_*` — specific to the evaluation

One column per parameter of that eval's params class, prefixed `param_`. These are
the experimental conditions, so they differ per evaluation:

| eval | columns |
|---|---|
| `scale_effects` | `param_prospect_ev`, `param_high_low_payoff_pct`, `param_N` |
| `self_other` | `param_subject`, `param_levels` |
| `realistic_vingettes` | `param_N` |

Each is **constant within a CSV**: every manifest param is a list, the runner takes
the Cartesian product, and each combination becomes its own log. List-valued params
(e.g. `param_levels`) are JSON-encoded. See
[eval_descriptions.md](eval_descriptions.md) for what each one means.

---

A `scale_effects` CSV therefore has 30 columns: 14 infra + 3 `param_*`, then the 13
guaranteed. 