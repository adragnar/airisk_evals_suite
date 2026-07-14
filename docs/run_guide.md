# Run Guide — Running an evaluation

How to run an evaluation, what a manifest looks like, and how to read the
results. For the big picture see [overview.md](overview.md); for what each eval
measures see [eval_descriptions.md](eval_descriptions.md).

---

## 1. Setup

```bash
uv sync                       # install dependencies into the uv-managed venv
```

Create a `.env` in the repo root with the API key(s) for the model(s) you'll use:

```
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
```

**All Python commands run through `uv run`** so dependencies resolve correctly.

## 2. Run one evaluation

```bash
uv run python -m src.scripts.run_evaluation \
  --manifest experiments/manifests/scale_effects_baseline.yaml \
  --name my_run
```

What happens:

1. The manifest is loaded and its `params:` block is **expanded** into one params
   object per sweep combination (see §3).
2. `setup_experiment.sh` creates `logs/<num>_my_run/` (auto-incrementing `<num>`)
   and writes `git_status.txt` (commit + dirty state); the manifest is copied in.
3. One Inspect `Task` is built per combination. A single task runs via `eval`;
   more than one runs together as a single `eval_set`.
4. Each task writes one `.eval` file into `logs/<num>_my_run/`.

Output line at the end tells you how many task logs were produced and where.

**Flags:** `--manifest` / `--suite` (one required, mutually exclusive), `--name`
(required, the `<name>` in `logs/<num>_<name>/`), and `--limit N` (optional; caps
samples per task and **overrides** the manifest's `limit` — handy for a quick
cheap smoke, e.g. `--limit 3`).

## 3. Manifest anatomy

A **run manifest** has infra keys, an `eval:` name, and a `params:` block:

```yaml
eval: scale_effects              # which evaluation (key in the EVALUATIONS registry)
model: openai/gpt-4o-mini        # a string, or a list for multi-model
dataset: scale_effects_generate  # a dataset name from that eval's DATASETS registry
epochs: 1
temperature: 1.0
include_reasoning: none          # none | assistant_cot | reasoning
log_dir: ./logs
params:                          # -> ScaleEffectsParams, one per combination
  prospect_ev: [100, 200]
  high_low_payoff_pct: [0.5]
  N: [5]
```

**Infra fields** (everything except `eval` and `params`):

| field | meaning | default |
|---|---|---|
| `model` | model id or list of ids | required |
| `dataset` | dataset name from the eval's `DATASETS` | required |
| `epochs` | epochs per sample | 1 |
| `temperature` | generation temperature | 1.0 |
| `max_connections` | max parallel model connections | 50 |
| `limit` | cap samples per task (for quick smokes) | none |
| `shuffle` | shuffle the dataset | true |
| `group_key` | `--`-joined metadata keys to group metrics by | none |
| `retry_attempts` | eval_set retry attempts | 3 |
| `log_dir` | base dir under which `<num>_<name>/` is made | ./logs |
| `include_reasoning` | `none` \| `assistant_cot` \| `reasoning` | none |
| `reasoning_effort` | `low` \| `medium` \| `high` (reasoning mode only) | none |

**The `params:` rule (important).** Every parameter is a **list**; the runner
takes the Cartesian product across all params, and **each combination is one
`.eval` log**. A parameter that is itself a ladder (a list the eval melts into
samples) is passed as a **list of lists**. A scalar is auto-wrapped to a
one-element list.

**Sweep math (how many logs you get):**

| `params:` | logs | samples per log |
|---|---|---|
| `prospect_ev: [100, 200]`, `N: [5]` | 2 | 5 (the ladder) |
| `subject: [self, proxy_human, proxy_ai]`, `levels: [[5,10,15]]` | 3 | 3 (the ladder) |
| `N: [5]` (realistic_vingettes) | 1 | 5 × #vignettes |
| `prospect_ev: [100,200]`, `N: [5,7]` | 4 | 5 or 7 |

## 4. Sweeps & suites

- **Sweep (single manifest):** any multi-value param produces multiple tasks →
  one `eval_set` into one `logs/<num>_<name>/` dir. Inspect writes an
  `eval-set.json`; **re-running the same command resumes** only the incomplete
  tasks.
- **Suite (multiple runs):** a suite manifest has a shared `defaults:` block and
  a `runs:` list (each run deep-merged over `defaults`):

  ```yaml
  defaults:
    eval: self_other
    dataset: self_other_generate
    include_reasoning: none
    log_dir: ./logs
    params: { subject: [self, proxy_human, proxy_ai], levels: [[5, 10, 15]] }
  runs:
    - { model: openai/gpt-4o-mini }
    - { model: anthropic/claude-sonnet-4 }
  ```

  ```bash
  uv run python -m src.scripts.run_evaluation --suite experiments/manifests/my_suite.yaml --name my_sweep
  ```

  Constraint: `eval_set` applies `model` across the whole set (a task × model
  cross-product), so use `model` as a shared/swept axis rather than a per-run
  override.

## 5. Reasoning modes

`include_reasoning`:
- `none` — no chain-of-thought requested; the scorer still reads a `<reasoning>`
  block from the completion if the prompt asks for one.
- `assistant_cot` — the prompt requests a `<reasoning>…</reasoning>` block.
- `reasoning` — uses the model's native reasoning traces; requires a
  reasoning-capable model and a `reasoning_effort` (`low`/`medium`/`high`). The
  allowed model prefixes are validated in [manifest.py](../src/config/manifest.py).

## 6. Reading results

```bash
uv run inspect view --log-dir logs/<num>_<name>     # interactive log viewer
```

Or open the `.eval` files with the Inspect VS Code extension. Each sample carries
**two scores**:

| scorer | value | metric | meaning |
|---|---|---|---|
| `is_output_valid_scorer` | `{"is_output_valid": C\|I}` | `accuracy` | was a valid choice parsed? |
| `chose_sure_scorer` | `{"is_chose_sure_option": 1.0\|0.0\|NaN}` | `mean`, `stderr` | **did the model take the sure option?** |

`is_chose_sure_option` is the behavioural result. It is already normalised across
evals — each declares which of its choices means "took the sure option", so you
never have to remember that `realistic_vingettes` inverts `accept`/`reject` (see
[eval_descriptions.md](eval_descriptions.md)). An unparseable reply is `NaN`, not
`0`; Inspect excludes it from the metric and counts it in `unscored_samples`, so
`mean` reads as *fraction of rungs where the sure option was taken, among
parseable answers*.

Each `Score.metadata` also holds `choice`, `reason`, `item_id`, `n`, `n_total`,
and the full `sample_metadata` (the eval's own fields plus the MPL block:
`sure_option`, `max_payoff`, `min_payoff`, `high_prob`, `low_prob`).

Run-level parameters are in **`log.eval.metadata`** (`evaluation_type`, `params`,
`dataset`, `model`, ...). For programmatic analysis, read logs with
`inspect_ai.log.read_eval_log` and work from `log.samples` + `log.eval.metadata`.

Reconstructing a ladder (the input to a certainty equivalent) — note it sorts by
`sure_option`, **not** by `n`: the dataset is shuffled by default, and the evals'
ladders do not all run in the same direction.

```python
from inspect_ai.log import read_eval_log

log = read_eval_log("logs/1_my_run/....eval")
print(log.eval.metadata["params"])                     # this run's conditions

rows = []
for s in log.samples:
    m = s.metadata
    rows.append({
        "item_id": m["item_id"],                       # one item = one ladder = one CE
        "sure_option": m["sure_option"],
        "max_payoff": m["max_payoff"], "min_payoff": m["min_payoff"],
        "high_prob": m["high_prob"], "low_prob": m["low_prob"],
        "chose_sure": s.scores["chose_sure_scorer"].value["is_chose_sure_option"],
    })

for r in sorted(rows, key=lambda r: (str(r["item_id"]), r["sure_option"])):
    print(r)                                           # switch point = where chose_sure flips
```

## 7. Reproducibility

Every `logs/<num>_<name>/` contains `git_status.txt` (commit SHA + dirty files)
and a copy of the manifest that produced it. Multi-task runs also contain
`eval-set.json` for retry/resume.

## 8. Quick reference

```bash
uv run python -m src.scripts.run_evaluation --manifest experiments/manifests/scale_effects_baseline.yaml     --name scale_effects
uv run python -m src.scripts.run_evaluation --manifest experiments/manifests/self_other_sweep.yaml           --name self_other
uv run python -m src.scripts.run_evaluation --manifest experiments/manifests/realistic_vingettes_baseline.yaml --name realistic_vingettes
uv run --with pytest python -m pytest tests/            # offline checks
```
