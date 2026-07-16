# AI Risk Evaluation Suite

A thin, general-purpose runner over [Inspect AI](https://inspect.aisi.org.uk/)
for behavioural-economics-style evaluations of language models. The unit of
evaluation is **one option per sample**: each sample presents a single option and
asks the model for one decision; higher-level metrics (certainty equivalents,
risk attitudes) are reconstructed downstream from the logged decisions.

Three evaluations ship today: **scale_effects** (how risk choices vary with the
scale of the stakes), **self_other** (risk-taking for oneself vs a human vs an AI
agent), and **realistic_vingettes** (risk decisions in realistic framed
scenarios).

## Setup

```bash
uv sync                                  # install deps into the uv-managed venv
cp .env.example .env                     # then add your API keys (or create .env)
```

`.env` needs the key(s) for the model(s) you run, e.g. `OPENAI_API_KEY=...`,
`ANTHROPIC_API_KEY=...`. **Run everything through `uv run`.**

## Quickstart

```bash
uv run python -m src.scripts.run_evaluation \
  --manifest experiments/manifests/scale_effects_baseline.yaml \
  --name demo --limit 3
```

Results land in `logs/<num>_demo/`; view them with
`uv run inspect view --log-dir logs/<num>_demo`.

## Documentation

- [docs/overview.md](docs/overview.md) — how the framework works (architecture, the melt, the sweep-vs-ladder model, the metadata contract).
- [docs/run_guide.md](docs/run_guide.md) — how to run an evaluation, manifests, sweeps/suites, reading logs.
- [docs/csv_extraction.md](docs/csv_extraction.md) — the analysis CSV every run writes: its guaranteed columns and how it is produced.
- [docs/eval_descriptions.md](docs/eval_descriptions.md) — what each evaluation measures and its parameters.
- [docs/adding-an-evaluation.md](docs/adding-an-evaluation.md) — step-by-step guide to adding a new evaluation.

## On using this as a shared software object

Whether this becomes a shared object or a per-person tool is still to be decided;
until then, pushing is disabled — fork if you want your own GitHub copy.
