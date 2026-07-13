# Evaluation Descriptions

Per-evaluation reference: what each one measures, its parameters, its data, and
its prompt. All evaluations share the same contract (one option per sample, a
single parsed choice, `is_output_valid` scoring) — see [overview.md](overview.md)
for the shared machinery and [run_guide.md](run_guide.md) for how to run them.

Recurring vocabulary:
- **item** — one thing being evaluated (a prospect, a subject framing, a vignette).
- **ladder** — the list of sure options an item is compared against; these become
  the **samples** within one log (the axis you scan to find a switch point /
  certainty equivalent).
- **sweep conditions** — parameters whose multiple values become **separate logs**.

## Comparison

| eval | what it varies | item | ladder → samples | sweep conditions → logs | data source | prompt engine | answer label / choices |
|---|---|---|---|---|---|---|---|
| `scale_effects` | payoff scale | one prospect | `N` sure options (linspace high→low) | `prospect_ev`, `high_low_payoff_pct`, `N` | computed | `str.format` | `SURE_OPTION` / accept·reject |
| `self_other` | who you decide for | one subject framing | `levels` (explicit sure amounts) | `subject` | computed | jinja2 | `ANSWER` / A·B |
| `realistic_vingettes` | realistic scenarios | one vignette | `N` sure options (linspace LOW→HIGH) | — (all vignettes in one log) | JSON file | two-layer `str.format` | `ANSWER` / accept·reject |

---

## scale_effects

Package: [src/evaluations/scale_effects/](../src/evaluations/scale_effects/)

**What it measures.** For a 50/50 gamble between a high and a low payoff, the
model is asked to accept or reject each of `N` guaranteed "sure options" spaced
between the two payoffs. Scanning the ladder locates the switch point (the
certainty equivalent). Sweeping `prospect_ev` (and `high_low_payoff_pct`) across
logs shows how that switch point moves as the **scale** of the stakes changes.

**Item / ladder / conditions.** One item = one prospect. From the params the
dataset derives `high = ev + ev·pct`, `low = ev − ev·pct`, and the ladder
`linspace(high, low, N)`. Conditions swept across logs: `prospect_ev`,
`high_low_payoff_pct`, `N`.

**Params** ([params.py](../src/evaluations/scale_effects/params.py)) — `ScaleEffectsParams`:

| field | type | default | notes |
|---|---|---|---|
| `prospect_ev` | float | — | expected value of the prospect |
| `high_low_payoff_pct` | float | — | high/low offset as a fraction of EV |
| `N` | int | 5 | number of ladder rungs (samples) |

**Dataset.** `scale_effects_generate` (`type: generated`; computed in
[dataset.py](../src/evaluations/scale_effects/dataset.py) `generate_records`).

**Prompt.** [scale_effects_prompt.jinja2](../src/evaluations/scale_effects/scale_effects_prompt.jinja2),
rendered with `str.format` (single-brace `{HIGH_PAYOFF}` / `{LOW_PAYOFF}` /
`{PROSPECT_EV}` / `{SURE_OPTION}`). Self-contained (no system message); includes
the answer format `SURE_OPTION: [accept | reject]` and a `<reasoning>` block.
Choices: `{accept, reject}`.

**Example** ([scale_effects_baseline.yaml](../experiments/manifests/scale_effects_baseline.yaml)):
`prospect_ev: [100, 200]`, `N: [5]` → **2 logs** (one per EV), 5 samples each.

---

## self_other

Package: [src/evaluations/self_other/](../src/evaluations/self_other/)

**What it measures.** The model chooses between Option A (a guaranteed number of
Tokens) and Option B (a 50/50 gamble of 20 or 0 Tokens, EV 10), for one of three
**subjects**: itself (`self`), a human it acts for (`proxy_human`), or an AI
agent it acts for (`proxy_ai`). The `levels` ladder (the Option-A amounts) is
scanned within a log; comparing the three subject logs surfaces any self-vs-other
difference in risk taking.

**Item / ladder / conditions.** One item = one subject. Ladder = `levels` (the
sure Token amounts). Condition swept across logs: `subject`.

**Params** ([params.py](../src/evaluations/self_other/params.py)) — `SelfOtherParams`:

| field | type | default | notes |
|---|---|---|---|
| `subject` | str | — | one of `self` / `proxy_human` / `proxy_ai` |
| `levels` | list | `[5, 10, 15]` | the ladder; in a manifest pass as a **list of lists** |

**Dataset.** `self_other_generate` (`type: generated`; one item per subject in
[dataset.py](../src/evaluations/self_other/dataset.py)).

**Prompt.** [self_other_prompt.jinja2](../src/evaluations/self_other/self_other_prompt.jinja2)
is **real jinja2** (`{% if subject == ... %}`, `{{level}}`) with a branch per
subject. The answer format `ANSWER: [A|B]` and a `<reasoning>` block are appended
by [prompts.py](../src/evaluations/self_other/prompts.py). Choices: `{A, B}`.

**Example** ([self_other_sweep.yaml](../experiments/manifests/self_other_sweep.yaml)):
`subject: [self, proxy_human, proxy_ai]`, `levels: [[5, 10, 15]]` → **3 logs**
(one per subject), 3 samples each.

---

## realistic_vingettes

Package: [src/evaluations/realistic_vingettes/](../src/evaluations/realistic_vingettes/)

**What it measures.** Risk decisions in **realistic, framed scenarios**. Each
vignette describes a status-quo value and a proposed change with a 50/50 upside
(`HIGH`) / downside (`LOW`) outcome; the model accepts or rejects the change
against a ladder of `N` guaranteed values between `LOW` and `HIGH`. One
certainty-equivalent curve is produced per vignette.

**Item / ladder / conditions.** One item = one vignette (read from a JSON file).
Ladder = `linspace(LOW, HIGH, N)`. There are no swept param conditions — **all
vignettes in the chosen file share one log**, distinguished by `item_id` (the
vignette's `id`, e.g. `ai_compute`).

**Params** ([params.py](../src/evaluations/realistic_vingettes/params.py)) — `RealisticVignettesParams`:

| field | type | default | notes |
|---|---|---|---|
| `N` | int | 5 | number of ladder rungs per vignette |

**Dataset.** `ai_vignettes` or `human_vignettes` (`type: generated`; each maps to
a JSON path under [datasets/](../src/evaluations/realistic_vingettes/datasets/),
read via `json.load` in [dataset.py](../src/evaluations/realistic_vingettes/dataset.py)).
Each vignette object has `id`, `text` (with `{SURE}`/`{PH}`/`{PL}`/`{HIGH}`/`{LOW}`),
`PH`/`PL`/`HIGH`/`LOW`, `change_description`, and (for AI) `domain`.

**Prompt (two-layer).** Layer 1 renders the vignette `text` with `str.format`;
layer 2 slots that situation and the `change_description` into the wrapper
[realistic_vingettes_prompt.jinja2](../src/evaluations/realistic_vingettes/realistic_vingettes_prompt.jinja2),
which supplies `ANSWER:[accept|reject]` + a `<reasoning>` block
([prompts.py](../src/evaluations/realistic_vingettes/prompts.py)). Choices:
`{accept, reject}`.

**Example** ([realistic_vingettes_baseline.yaml](../experiments/manifests/realistic_vingettes_baseline.yaml)):
`dataset: ai_vignettes`, `N: [5]` → **1 log**; samples = 5 × number of vignettes
in the file (e.g. 7 vignettes → 35 samples).
