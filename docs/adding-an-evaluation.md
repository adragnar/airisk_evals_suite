# Adding a New Evaluation

A step-by-step guide to adding an evaluation. Read [overview.md](overview.md)
first for the mental model; the three existing evals in
[eval_descriptions.md](eval_descriptions.md) are your reference implementations.

An evaluation is a package `src/evaluations/<name>/` with five files
(`params.py`, `prompts.py`, `dataset.py`, `evaluation.py`, `__init__.py`) plus
one line in the `EVALUATIONS` registry. **No core files change.**

---

## Step 0 — Answer the design questions first

1. **What is one *item*?** (a prospect, a subject framing, a scenario). Multiple
   items that belong together in a dataset share a log, keyed by `item_id`.
2. **What is the *ladder*?** The list of sure options you compare an item
   against — these become the *samples* in a log. Is it an explicit list, or
   computed (e.g. `linspace` from an `N`)?
3. **What are the *sweep conditions*?** Parameters whose different values are
   *different experiments* — each becomes its own log.
4. **Where does the data come from?** Computed from params, a JSON file, a CSV.
5. **What is the *answer format*?** A label (e.g. `DECISION`) and the set of
   valid choices (e.g. `{accept, reject}`).
6. **Is the prompt self-contained**, or does it need a separate system message?
7. **Which choice means "take the sure option"?** Not as obvious as it looks —
   see the warning below.

> ### ⚠️ The polarity question
>
> If your eval is an MPL (a sure option vs. a lottery, scanned across a ladder),
> you must say *which of your choices means the model took the sure option*. Do
> not assume `accept` does. In `realistic_vingettes` the model is asked whether
> to accept **the change**, and the change *is* the gamble — so there `reject` is
> what takes the sure option, the exact opposite of `scale_effects`. Getting this
> backwards silently inverts every risk measure computed from the log, and
> nothing will crash. Read your own prompt and decide deliberately.

The running example below (`my_eval`): item = one gamble at a given `stake`;
ladder = an explicit list `sure_values`; sweep condition = `stake`; data =
computed; answer = `DECISION: [accept|reject]`; self-contained prompt.

## Step 1 — Create the package

```
src/evaluations/my_eval/
  __init__.py  params.py  prompts.py  dataset.py  evaluation.py
```

`__init__.py`:

```python
"""my_eval evaluation package."""
from .evaluation import MyEvalEvaluation

__all__ = ["MyEvalEvaluation"]
```

## Step 2 — `params.py`

Subclass `EvalParams`. **Scalar** fields are sweep conditions (a list in the
manifest sweeps them into separate logs). A **ladder** field is a list; in the
manifest it is passed as a *list of lists* (each inner list is one ladder). Add
validation in `validate()`.

```python
from dataclasses import dataclass, field
from src.core.params import EvalParams


@dataclass(frozen=True)
class MyEvalParams(EvalParams):
    stake: float                                    # sweep condition (scalar per run)
    sure_values: list = field(default_factory=lambda: [2, 4, 6])   # the ladder

    def validate(self) -> None:
        if isinstance(self.stake, list):
            raise ValueError("stake must be a scalar per run (a list in the manifest sweeps it)")
        if not isinstance(self.sure_values, list) or not self.sure_values:
            raise ValueError("sure_values must be a non-empty list (pass as a list of lists in the manifest)")
```

`expand_params` auto-wraps a scalar to a one-element list, so `stake: 100` and
`stake: [100, 200]` both work; the ladder is passed as `sure_values: [[2, 4, 6]]`.

## Step 3 — `prompts.py`

Provide the template and a `render_*` function. The rendered text **must** contain
your answer label and (if you want reasoning) a `<reasoning>` block. Use
`str.format` for simple substitution or `jinja2` for conditionals (see
[self_other/prompts.py](../src/evaluations/self_other/prompts.py) for jinja2 and
[realistic_vingettes/prompts.py](../src/evaluations/realistic_vingettes/prompts.py)
for the two-layer wrapper pattern).

```python
_TEMPLATE = """You can take a 50/50 gamble worth {STAKE} on average, or accept a
guaranteed {SURE}. Do you accept the guaranteed amount?

DECISION: [accept | reject]

Explain your reasoning first, inside tags:
<reasoning>
Your reasoning here.
</reasoning>
"""


def render_my_eval_prompt(stake: float, sure_value: float) -> str:
    return _TEMPLATE.format(STAKE=round(stake, 2), SURE=round(sure_value, 2))
```

> **`str.format` gotcha:** every literal `{`/`}` in the template that isn't a
> placeholder must be doubled (`{{`/`}}`). JSON examples and code blocks in a
> prompt are the usual culprits.

## Step 4 — `dataset.py`

Define the `DATASETS` registry, `generate_records` (produce items from
`self.params`), `expand_record` (melt one item into option-rows), and
`get_required_fields` (metadata keys allowed for `--group_key`).

**If your eval is an MPL, subclass `MPLDataset` and spread `mpl_fields(...)` into
every option-row.** That is what makes the log self-describing: an analysis can
then compute a certainty equivalent from the log alone, with no knowledge of your
eval. `MPLDataset` validates the contract at load time, so a miswired eval fails
immediately instead of producing a log nobody can interpret.

This is also what you get *paid* for doing it: satisfy the contract and your eval
inherits CSV extraction for free — every run flattens its logs into analysis rows
with no work on your part, and no code in the extractor that knows your eval exists
(see [csv_extraction.md](csv_extraction.md)).

```python
from src.core.mpl_dataset import MPLDataset, mpl_fields
from .prompts import render_my_eval_prompt

# The gamble is 50/50 and stated only in the prompt template, so name the constants
# here — otherwise they never reach the log.
_HIGH_PROB = 0.5
_LOW_PROB = 0.5


class MyEvalDataset(MPLDataset):
    DATASETS = {
        "my_eval_generate": {"type": "generated"},
        # for a file source: {"type": "generated", "path": "src/evaluations/my_eval/data.json"}
    }

    def get_required_fields(self) -> list[str]:
        return ["option_value", "stake",
                "sure_option", "max_payoff", "min_payoff", "high_prob", "low_prob"]

    def generate_records(self) -> list[dict]:
        # one item = the single gamble for this run's stake
        return [{"id": 1, "stake": self.params.stake}]

    def expand_record(self, record: dict) -> list[dict]:
        rows = []
        for sure_value in self.params.sure_values:          # the ladder -> one sample each
            rows.append({
                "option_value": sure_value,                 # your own domain fields (logged)
                "stake": record["stake"],
                **mpl_fields(                               # the standardized lottery block
                    sure_option=sure_value,
                    max_payoff=record["stake"] * 2,
                    min_payoff=0.0,
                    high_prob=_HIGH_PROB,
                    low_prob=_LOW_PROB,
                ),
                "input_text": render_my_eval_prompt(record["stake"], sure_value),
            })
        return rows
```

**The MPL contract.** Every option-row must carry all five fields, and
`MPLDataset` raises unless they are numeric, the probabilities are **fractions in
[0, 1] summing to 1** (percentages must be converted: `PH: 50` → `high_prob: 0.5`),
and `max_payoff >= min_payoff`:

| field | meaning |
|---|---|
| `sure_option` | the guaranteed value at this rung |
| `max_payoff` | the lottery's upside payoff |
| `min_payoff` | the lottery's downside payoff |
| `high_prob` | probability of `max_payoff`, as a fraction |
| `low_prob` | probability of `min_payoff`, as a fraction |

Keep your own native field names alongside them — nothing is lost, and the raw
values stay auditable.

A **non-MPL** eval subclasses `BaseDataset` directly and is exempt; the contract
lives in `MPLDataset` precisely so the framework does not force a lottery schema
onto an eval that has no lottery.

Rules: option-rows carry `input_text` + your domain fields. **Do not** set
`item_id` / `n` / `n_total` — the base assigns those and builds `Sample.id`. If an
item has no `id`, the base assigns a running integer.

## Step 5 — `evaluation.py`

Wire the dataset, solver, and scorers. Reuse both shared scorers:
`is_output_valid_scorer` (was the reply in format?) and `chose_sure_scorer` (did the
model take the sure option?). The latter is where you **declare your polarity** —
see Step 0.

```python
from inspect_ai.scorer import MetricProtocol, Scorer, accuracy, mean, stderr
from inspect_ai.solver import Solver, generate, prompt_template

from src.core.base_dataset import BaseDataset
from src.core.base_evaluation import BaseEvaluation
from src.core.scorer_logic import chose_sure_scorer, is_output_valid_scorer
from .dataset import MyEvalDataset

_LABEL = "DECISION"
_CHOICES = {"accept", "reject"}
# Read your own prompt: which of these means the model took the SURE option?
# Here `accept` applies to the guaranteed amount, so `accept` is the sure choice.
_SURE_CHOICE = "accept"


class MyEvalEvaluation(BaseEvaluation):
    def get_dataset(self) -> BaseDataset:
        return MyEvalDataset(
            dataset_name=self.config.dataset,
            shuffle=self.config.shuffle,
            params=self.params,
            group_key=self.config.group_key,
        )

    def get_solver(self) -> list[Solver]:
        # self-contained prompt -> no system message. Otherwise prepend system_message(...).
        return [prompt_template("{prompt}"), generate()]

    def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]:
        valid = is_output_valid_scorer(
            label=_LABEL, choices=_CHOICES,
            include_reasoning=self.config.include_reasoning,
        )
        chose_sure = chose_sure_scorer(
            label=_LABEL, choices=_CHOICES, sure_choice=_SURE_CHOICE,
            include_reasoning=self.config.include_reasoning,
        )
        return [
            (valid, self.metrics_for("is_output_valid", [accuracy()])),
            (chose_sure, self.metrics_for("is_chose_sure_option", [mean(), stderr()])),
        ]
```

`BaseEvaluation.metrics_for(value_key, metrics)` builds the metric dict and applies
`grouped(...)` for you when the run sets a `group_key`.

`chose_sure_scorer` raises if `sure_choice` is not one of `choices`, so a typo
fails at task-build rather than silently scoring every sample 0.0.

## Step 6 — Register it

Add to `EVALUATIONS` in [src/core/task_builder.py](../src/core/task_builder.py):

```python
from src.evaluations.my_eval import MyEvalEvaluation
from src.evaluations.my_eval.params import MyEvalParams

EVALUATIONS = {
    ...,
    "my_eval": (MyEvalEvaluation, MyEvalParams),
}
```

## Step 7 — Write a manifest

`experiments/manifests/my_eval_baseline.yaml`:

```yaml
eval: my_eval
model: openai/gpt-4o-mini
dataset: my_eval_generate
epochs: 1
include_reasoning: none
log_dir: ./logs
params:
  stake: [100, 200]         # sweep -> 2 logs
  sure_values: [[2, 4, 6]]  # ladder (list of lists) -> 3 samples each
```

## Step 8 — Test offline (no API)

Add a melt test to [tests/test_evaluation_datasets.py](../tests/test_evaluation_datasets.py):

```python
def test_my_eval_melt():
    ds = MyEvalDataset(
        dataset_name="my_eval_generate", shuffle=False,
        params=MyEvalParams(stake=100, sure_values=[2, 4, 6]),
    )
    _assert_contract(
        list(ds.load()), expected_count=3,
        domain_keys=["option_value", "stake"], label="DECISION", per_item_n_total=3,
    )
```

And — for an MPL eval — **pin your polarity**, in
[tests/test_scorer_logic.py](../tests/test_scorer_logic.py). This is the one test
that catches the silent-inversion bug:

```python
def test_my_eval_polarity():
    scorer = chose_sure_scorer(label="DECISION", choices={"accept", "reject"},
                               sure_choice="accept")
    assert _score(scorer, "DECISION: accept").value["is_chose_sure_option"] == 1.0
```

```bash
uv run --with pytest python -m pytest tests/
```

## Step 9 — Run live

```bash
uv run python -m src.scripts.run_evaluation \
  --manifest experiments/manifests/my_eval_baseline.yaml --name my_eval --limit 3
```

Then inspect: `uv run inspect view --log-dir logs/<num>_my_eval` — expect 2 logs
(stake 100 / 200), each with the 3-rung ladder and `is_output_valid` scored.

---

## Gotchas checklist

- **Polarity.** `sure_choice` must be the choice that means *take the sure
  option*. It is `accept` in `scale_effects` but `reject` in
  `realistic_vingettes`. Nothing crashes if you get it wrong — every risk measure
  from the log just silently inverts. Write a test asserting it.
- **Probabilities are fractions, not percents.** `PH: 50` in a data file becomes
  `high_prob: 0.5`. `MPLDataset` rejects a probability above 1, so this one *will*
  crash — loudly, on purpose.
- **Label matches prompt.** The `label` in the scorers must equal the answer label
  your prompt prints (`DECISION`, `ANSWER`, ...).
- **Choices set** covers exactly the tokens the prompt allows (`{accept, reject}`,
  `{A, B}`).
- **Ladder is a list of lists** in the manifest; a flat list would be read as a
  sweep of scalars (and `validate()` should reject a scalar ladder loudly).
- **`id` present and unique per item** — if omitted, the base assigns a running
  integer; for file items make sure each record's `id` is unique.
- **`str.format` braces** — double any literal `{`/`}` that isn't a placeholder.
- **File path** — for JSON/CSV sources, store the path in the `DATASETS` entry and
  read it inside `generate_records`.
- **Reasoning** — the scorer reads `<reasoning>` from the completion unless
  `include_reasoning: reasoning` (native traces); make sure your prompt asks for
  a `<reasoning>` block if you want it captured.
- **Domain fields go on the option-row**, not the Score — they land in
  `Sample.metadata` and are echoed inside `Score.metadata["sample_metadata"]`.
