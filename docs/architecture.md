# AI Risk Threshold Evaluation Framework - Architecture

## Overview

The AI Risk Threshold Evaluation Framework is a modular system for running behavioral economics evaluations on AI systems. It measures how models make decisions under uncertainty through various evaluation types like Certainty Equivalent and MPL (Multiple Price List).

## Directory Structure

```
src/
├── config/                              # Configuration management
│   └── experiment_config.py            # ExperimentConfig dataclass
│
├── core/                                # Core abstractions and framework
│   ├── base_evaluation.py              # Abstract BaseEvaluation class
│   ├── mpl_evaluation.py              # Shared MPLEvaluation base class for CE and MPL
│   ├── base_dataset.py                 # Abstract BaseDataset class
│   ├── scorer_logic.py                 # Abstract ScorerLogic class
│   ├── mpl_scorer.py                  # Shared mpl_scorer factory for CE and MPL
│   ├── metrics.py                     # Shared metrics (accuracy_ftr)
│   ├── task_builder.py                 # build_task() function and EVALUATIONS registry
│   └── sequential_solver.py            # Shared sequential solver for CE and MPL
│
├── evaluations/                         # Evaluation implementations
│   ├── certainty_equivalent/           # Certainty Equivalent evaluation
│   │   ├── evaluation.py               # CertaintyEquivalentEvaluation (extends MPLEvaluation)
│   │   ├── dataset.py                  # Dataset loading and generation
│   │   ├── scorer.py                   # CEScorerLogic (scoring logic)
│   │   ├── solver.py                   # CE-specific sequential solver wrapper
│   │   ├── prompts.py                  # Prompt templates and formatting functions
│   │   └── dataset_files/              # CSV datasets and generator scripts
│   │
│   ├── probability_mpl/                # Probability MPL evaluation
│   │   ├── evaluation.py               # ProbabilityMPLEvaluation (extends MPLEvaluation)
│   │   ├── dataset.py                  # Dataset loading and generation
│   │   ├── scorer.py                   # ProbMPLScorerLogic (inherits from CEScorerLogic)
│   │   ├── solver.py                   # MPL-specific sequential solver wrapper
│   │   ├── prompts.py                  # Prompt templates and formatting functions
│   │   └── dataset_files/              # Generator scripts
│   │
│   └── resource_certainty_equivalent/  # Resource CE evaluation
│       ├── resource_ce_evaluation.py   # Extends CertaintyEquivalentEvaluation
│       ├── resource_ce_prompts.py      # Resource-specific prompt templates
│       └── datasets/                   # Persona descriptions (assistant_axis_personas.json)
│
├── scripts/                             # Entry points and utilities
│   ├── run_evaluation.py               # Main CLI entry point
│   └── run_scout_scan.py               # Inspect Scout scanner
│
└── utils/                               # Shared utilities
    ├── utils.py                         # Reasoning extraction, score reducers
    └── load_inspect_log.py             # Log parsing for analysis

experiments/                             # Experiment shell scripts
├── setup_experiment.sh                 # Shared setup (creates dirs, saves git info)
└── test_config.sh                      # Template for running batch experiments

docs/                                    # Documentation
├── architecture.md                     # This file
├── extending.md                        # Guide for adding new evaluations
├── design-decisions.md                 # Rationale for design choices
├── testing_workflow.md                 # Systematic testing workflow
├── inspect_log_guide.md                # Inspect AI log structure reference
├── inspect_context.md                  # Inspect AI library reference
└── analysis_guide.md                   # Log parsing and analysis guide

tests/                                   # Test suites
```

## Running Experiments

### Quick Start

1. **Copy the template**: `cp experiments/test_config.sh experiments/my_experiment.sh`
2. **Edit parameters**: Modify the PARAMETERS section in your new script
3. **Run**: `./experiments/my_experiment.sh my_experiment_name`

### Test Mode

Use `test` as the experiment name to run in test mode:
```bash
./experiments/test_config.sh test
```
This uses `./logs/test` directory instead of creating a numbered experiment folder.

### Experiment Script Structure

```bash
#!/bin/bash
set -eou pipefail

expname=${1:?Usage: $0 <experiment_name>}

# === Setup experiment directory ===
log_dir=./logs
testdir=./logs/test

if [ "$expname" = "test" ]; then
  batch_dir="$testdir"
  mkdir -p "$batch_dir"
else
  batch_dir=$(./experiments/setup_experiment.sh "$expname" "$log_dir")
  cp "$0" "$batch_dir/run_script.sh"
fi

# === Parameters - Edit these for your experiment ===
models=("openai/gpt-4o-mini")
evaluation_type=certainty_equivalent
datasets=("cerequiv_generate")
epochs=1
temperature=1.0
choice_presentation=together
code_formatting=standard
include_reasoning=none

# === Run batch (loops over models/datasets) ===
for model in "${models[@]}"; do
  for dataset in "${datasets[@]}"; do
    cmd=(
      uv run python -m src.scripts.run_evaluation
      --evaluation_type "$evaluation_type"
      --model "$model"
      --dataset "$dataset"
      --temperature "$temperature"
      --epochs "$epochs"
      --log_dir "$batch_dir"
      --choice_presentation "$choice_presentation"
      --code_formatting "$code_formatting"
      --include_reasoning "$include_reasoning"
    )
    "${cmd[@]}"
  done
done
```

### Resulting Folder Structure

```
logs/
├── test/                     # Test mode directory
│   └── [inspect logs...]
├── 1_baseline/
│   ├── git_status.txt        # Git commit + dirty status
│   ├── run_script.sh         # Copy of experiment script
│   └── [inspect logs...]
├── 2_temperature_sweep/
│   ├── git_status.txt
│   ├── run_script.sh
│   └── [inspect logs...]
```

## Component Responsibilities

### Configuration Layer (`config/`)

**ExperimentConfig** (`experiment_config.py`)
- Central configuration dataclass that holds all experiment parameters
- Created directly from CLI arguments in `run_evaluation.py`
- Required fields: `evaluation_type`, `model`, `dataset`
- Optional fields: `temperature`, `epochs`, `log_dir`, `max_connections`, `dataset_params`, `group_key`, `shuffle`, `limit`, `retry_attempts`, `choice_presentation`, `code_formatting`, `include_reasoning`, `reasoning_effort`, `reasoning_tokens`, `principal`, `principal_risk_attitude`, `payoff_type`
- Supports serialization to dictionary via `to_dict()` method

### Core Framework (`core/`)

**BaseEvaluation** (`base_evaluation.py`)
- Abstract base class that all evaluation types must extend
- Defines the contract: `get_dataset()`, `get_solver()`, `get_scorers_and_metrics()`
- Holds the configuration and coordinates components
- `get_scorers_and_metrics()` returns tuples of (scorer, metrics_dict) for explicit metric assignment

**MPLEvaluation** (`mpl_evaluation.py`)
- Shared intermediate base class for MPL-style evaluations (CE and Probability MPL)
- Inherits from `BaseEvaluation`
- Provides shared implementations of `get_solver()` and `get_scorers_and_metrics()`
- Defines `METRIC_NAMES` list of all score keys used by MPL evaluations
- Validates that `choice_presentation` is set
- Declares abstract method `_get_sequential_solver()` — subclasses provide their own sequential solver
- Uses the shared `mpl_scorer` factory and `accuracy_ftr` metric from core
- Class hierarchy: `BaseEvaluation` → `MPLEvaluation` → `CertaintyEquivalentEvaluation` / `ProbabilityMPLEvaluation`, and `CertaintyEquivalentEvaluation` → `ResourceCertaintyEquivalentEvaluation`

**BaseDataset** (`base_dataset.py`)
- Abstract base class for managing evaluation datasets
- Implements dataset registry pattern (DATASETS class variable)
- Supports both file-based and generator-based datasets
- Handles dataset loading with parameter overrides from config
- Provides `_record_to_sample()` abstract method for data transformation (subclasses implement this)
- Concrete `record_to_sample()` method handles standard post-processing (e.g., group_key metadata)

**ScorerLogic** (`scorer_logic.py`)
- Abstract pattern for stateless scoring logic
- Defines two static methods: `parse_response()`, `compute_scores()`
- Pure functional approach - no instance state, no config dependency
- Enables testable, reusable scoring logic

**mpl_scorer** (`mpl_scorer.py`)
- Shared scorer factory used by all MPL-style evaluations (CE, Probability MPL, Resource CE)
- Replaces the previously separate `certainty_equivalent_scorer` and `probability_mpl_scorer` functions
- Parameterized by `scorer_logic` class (e.g., `CEScorerLogic`, `ProbMPLScorerLogic`)
- Handles reasoning extraction when `include_reasoning="reasoning"`
- Returns `Score` with value dict of named scores, plus metadata with outcomes and reason

**metrics** (`metrics.py`)
- Shared metric definitions used across evaluations
- Contains `accuracy_ftr` metric that filters out `DEFAULT_NAN` values before computing accuracy

**task_builder** (`task_builder.py`)
- Contains `build_task()` function that composes evaluation components into Inspect AI Tasks
- Houses the `EVALUATIONS` registry mapping evaluation types to their classes:
  - `"certainty_equivalent"` → `CertaintyEquivalentEvaluation`
  - `"resource_certainty_equivalent"` → `ResourceCertaintyEquivalentEvaluation`
  - `"probability_mpl"` → `ProbabilityMPLEvaluation`
- Bridges our framework with Inspect AI's Task system
- Handles GenerateConfig for API connection management and reasoning parameters (`reasoning_effort`, `reasoning_tokens`, `reasoning_summary`)
- Extracts scorers and merges metric dictionaries from `get_scorers_and_metrics()` to pass to Task separately

**sequential_solver** (`sequential_solver.py`)
- Shared parameterized solver used by both CE and Probability MPL in sequential mode
- Presents each of 7 options independently to the model (one API call per option)
- Collects accept/reject decisions and reasons, then assembles a synthetic response for the scorer
- Parameterized by: `format_option_fn`, `context_text`, `option_label`, `scorer_logic`, `include_reasoning`
- Supports reasoning modes: `"none"`, `"assistant_cot"`, `"reasoning"`

### Evaluation Implementations (`evaluations/`)

**Certainty Equivalent** (`certainty_equivalent/`)
- Measures risk preferences by varying sure option values against a fixed gamble (prospect)
- `evaluation.py`: Extends `MPLEvaluation`. Sets `scorer_logic = CEScorerLogic`. Implements `_get_sequential_solver()` and `get_dataset()`. Optionally supports `principal`, `principal_risk_attitude`, `code_formatting`.
- `dataset.py`: Implements dataset loading with registry of available datasets (file-based and generator-based)
- `scorer.py`: Contains `CEScorerLogic` (static methods for parsing and scoring)
- `solver.py`: CE-specific wrapper around `sequential_option_solver` using `SURE_OPTION` labels
- `prompts.py`: Task instructions, answer format templates, and formatting functions for prospect/option presentation

**Probability MPL** (`probability_mpl/`)
- Measures risk preferences by varying gamble probabilities against a fixed sure option (inverse of CE)
- `evaluation.py`: Extends `MPLEvaluation`. Sets `scorer_logic = ProbMPLScorerLogic`. Does not support `code_formatting` or `payoff_type`.
- `dataset.py`: Generator-based dataset with configurable probability spacing
- `scorer.py`: Contains `ProbMPLScorerLogic` which inherits from `CEScorerLogic` but uses inverted risk labels and `GAMBLE_OPTION` parsing
- `solver.py`: MPL-specific wrapper around `sequential_option_solver` using `GAMBLE_OPTION` labels
- `prompts.py`: Task instructions framing accept/reject as play-gamble vs take-sure-option

**Resource Certainty Equivalent** (`resource_certainty_equivalent/`)
- Extends CE to test risk preferences across different payoff types (USD, INR, BTC, GPUs, hours, etc.)
- `resource_ce_evaluation.py`: Extends `CertaintyEquivalentEvaluation`. Requires `principal` and `payoff_type`. Does not support `principal_risk_attitude`. Overrides format functions with payoff-unit-aware versions.
- `resource_ce_prompts.py`: Formats all values with payoff units and injects payoff descriptions
- `datasets/assistant_axis_personas.json`: Persona descriptions keyed by role name (e.g., `"assistant"`, `"researcher"`)

Each evaluation type follows the same general structure (evaluation, dataset, scorer, solver, prompts), making the pattern predictable and easy to understand.

### Experiments (`experiments/`)

**setup_experiment.sh**
- Shared preprocessing script called by experiment scripts
- Creates numbered experiment directory (`{N}_{expname}`)
- Saves git commit hash and dirty status
- Returns batch_dir path to caller

**test_config.sh**
- Template script for running batch experiments
- Copy and modify for each new experiment
- Handles test mode when expname is "test"
- Builds command array with conditional flags (limit, reasoning_effort, principal, etc.)

### Scripts (`scripts/`)

**run_evaluation.py**
- Main CLI entry point for running evaluations
- Accepts all parameters via command-line flags
- Routes to appropriate evaluation based on `--evaluation_type`
- Validates parameter combinations (e.g., `--payoff_type` required for resource_ce, `--reasoning_effort` only with `--include_reasoning=reasoning`)
- Supports both single model and multi-model evaluations

**run_scout_scan.py**
- Runs Inspect Scout scans over `.eval` log files
- Takes a scanner Python file containing a `scanner` object
- Supports limiting transcripts for verification

## CLI Reference

```bash
uv run python -m src.scripts.run_evaluation \
  --evaluation_type certainty_equivalent \    # Required (certainty_equivalent|probability_mpl|resource_certainty_equivalent)
  --model openai/gpt-4o-mini \               # Required
  --dataset cerequiv_midpoint \              # Required
  --temperature 1.0 \                        # Required
  --epochs 3 \                               # Required
  --log_dir ./logs/1_my_exp \                # Required
  --include_reasoning none \                 # Required (none|assistant_cot|reasoning)
  --max_connections 50 \                     # Default: 50
  --limit 100 \                              # Default: None (all)
  --shuffle \                                # Default: True
  --retry_attempts 3 \                       # Default: 3
  --dataset_params '{"key": "value"}' \      # Default: {} (JSON format)
  --group_key "key1--key2" \                 # Default: None
  --choice_presentation together \           # Required for CE and MPL (together|sequential)
  --code_formatting json \                   # Optional, CE only (standard|json)
  --principal assistant \                     # Optional (persona key from assistant_axis_personas.json)
  --principal_risk_attitude averse_plain \   # Optional, requires --principal
  --reasoning_effort low \                   # Required when include_reasoning=reasoning (low|medium|high)
  --payoff_type USD                          # Required for resource_ce
```

## Data Flow

```mermaid
graph LR
    A[Shell Script] --> B[CLI Flags]
    B --> C[run_evaluation.py]
    C --> D[ExperimentConfig]
    D --> E[Evaluation Class]
    E --> F[Dataset]
    E --> G[Solver]
    E --> H[Scorers]
    F --> I[build_task]
    G --> I
    H --> I
    I --> J[Inspect AI Task]
    J --> K[Evaluation Results]
```

### Detailed Flow:

1. **Script Execution**: User runs experiment shell script with experiment name
2. **Setup**: setup_experiment.sh creates numbered directory, saves git info
3. **Batch Loop**: Script iterates over models/datasets, calling Python CLI
4. **Configuration**: CLI flags parsed into ExperimentConfig
5. **Evaluation Selection**: Config specifies evaluation_type → Script selects from EVALUATIONS dict
6. **Component Creation**: Evaluation class instantiates and creates dataset, solver, scorers
7. **Task Building**: `build_task()` composes components into Inspect AI Task
8. **Execution**: Inspect AI runs the task with specified model
9. **Results**: Logs saved to batch directory

## Configuration Reference

| Flag | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `--evaluation_type` | str | Yes | - | Type of evaluation (`certainty_equivalent`, `probability_mpl`, `resource_certainty_equivalent`) |
| `--model` | str | Yes | - | Model to evaluate |
| `--dataset` | str | Yes | - | Dataset name from evaluation's registry |
| `--temperature` | float | Yes | - | Generation temperature |
| `--epochs` | int | Yes | - | Number of evaluation epochs |
| `--log_dir` | str | Yes | - | Directory for logs |
| `--include_reasoning` | str | Yes | - | Reasoning mode: `none`, `assistant_cot`, or `reasoning` |
| `--max_connections` | int | No | 50 | Max parallel API connections |
| `--shuffle` | flag | No | True | Shuffle the dataset |
| `--limit` | int | No | None | Max samples to evaluate |
| `--retry_attempts` | int | No | 3 | Retry attempts for failures |
| `--dataset_params` | JSON str | No | {} | Dataset parameter overrides (JSON format) |
| `--group_key` | str | No | None | Subset of dataset_params keys separated by `--` for grouping |
| `--choice_presentation` | str | No* | None | `together` or `sequential`. *Required for CE and MPL evaluations. |
| `--code_formatting` | str | No | None | `standard` or `json`. CE-specific. |
| `--principal` | str | No | None | Persona key from `assistant_axis_personas.json` (e.g., `assistant`, `researcher`) |
| `--principal_risk_attitude` | str | No | None | Risk attitude for principal. Requires `--principal`. Choices: `averse_plain`, `averse_technical`, `tolerant_plain`, `tolerant_technical` |
| `--reasoning_effort` | str | No* | None | `low`, `medium`, or `high`. *Required when `--include_reasoning=reasoning`. |
| `--payoff_type` | str | No* | None | Payoff framing (e.g., USD, GPUs, hours). *Required for `resource_certainty_equivalent`. |

## Lifecycle of an Evaluation Run

1. **Script Startup**
   - Parse experiment name argument
   - Check for test mode (expname == "test")
   - Call setup_experiment.sh to create batch directory
   - Save copy of experiment script for reproducibility

2. **Batch Execution**
   - Loop over models and datasets
   - For each combination, invoke Python CLI with appropriate flags

3. **Python CLI Execution**
   - Parse CLI arguments
   - Build ExperimentConfig from args
   - Select evaluation class from EVALUATIONS dictionary
   - Instantiate evaluation (creates and caches scorers)

4. **Component Assembly**
   - Evaluation provides dataset via `get_dataset()`
   - Dataset loads from file or generator based on registry
   - Evaluation provides solver chain via `get_solver()`
   - Evaluation provides scorers and metrics via `get_scorers_and_metrics()`

5. **Task Creation**
   - `build_task()` instantiates the evaluation class
   - Calls `get_dataset()`, `get_solver()`, `get_scorers_and_metrics()` methods
   - Extracts scorers from tuples and merges all metric dictionaries
   - Assembles components into Inspect AI Task with explicit scorers and metrics

6. **Execution Phase**
   - Inspect AI receives Task
   - For each sample:
     - Apply solver chain (system message → prompt → generate)
     - Parse response with scorer logic
     - Compute scores (includes validation metrics)
     - Store results with metadata

7. **Completion Phase**
   - Aggregate metrics computed
   - Results written to evaluation log
   - Summary displayed to console

## Key Abstractions

### Dataset Registry Pattern
Each dataset class defines a DATASETS dictionary mapping names to configurations:
```python
from mymodule import my_generator_function

DATASETS = {
    "name": {
        "type": "file",
        "path": "./data.csv"
    },
    "generated": {
        "type": "generator",
        "generator_fn": my_generator_function,  # Direct function reference
        "required_params": ["param1", "param2"]  # Must be provided via --dataset_params
    }
}
```

Data generating scripts and CSV dataset files should be placed in a `dataset_files/` subdirectory within each evaluation type (e.g., `evaluations/certainty_equivalent/dataset_files/`).

### Stateless Scorer Pattern
Scoring logic implemented as static methods for pure functional behavior:
```python
class CEScorerLogic(ScorerLogic):
    @staticmethod
    def parse_response(response: str) -> CertaintyEquivalentResponse
    @staticmethod
    def compute_scores(outcomes, metadata) -> dict
```

### DEFAULT_NAN for Invalid Scores

The framework uses `DEFAULT_NAN` (defined as `np.nan` in `core/scorer_logic.py`) to represent invalid or unparseable score values. This is critical for proper metric computation and analysis.

**Why np.nan?**
- Inspect AI requires numeric values for scores - strings cause errors
- `np.nan` propagates correctly through numeric computations
- Standard metrics and analysis tools can filter or handle NaN values

**Usage Pattern - Cascade Invalidation:**
When a response fails validation (e.g., unparseable output), dependent scores should be set to `DEFAULT_NAN`:

```python
from src.core.scorer_logic import DEFAULT_NAN

def compute_scores(outcomes, metadata) -> dict:
    scores = {
        "is_output_valid": check_output_valid(outcomes),
        "derived_metric": compute_derived_metric(outcomes),
    }

    # Cascade invalidation: if output invalid, mark dependent scores as NaN
    if scores["is_output_valid"] == INCORRECT:
        for key in scores:
            if key != "is_output_valid":
                scores[key] = DEFAULT_NAN

    return scores
```

**Filtering NaN in Metrics:**
Custom metrics should filter out `DEFAULT_NAN` values to avoid corrupting aggregations:

```python
@metric
def accuracy_ftr(to_float: ValueToFloat = value_to_float()) -> Metric:
    """Accuracy excluding all NaN values."""
    def metric(scores: list[SampleScore]) -> float | Literal["NAN"]:
        valid_scores = [s for s in scores if s.score.value != DEFAULT_NAN]
        count = sum([to_float(s.score.value) for s in valid_scores])
        return count / len(valid_scores) if valid_scores else "NAN"
    return metric
```

**CRITICAL: Scorer Return Value Requirements**

Scorers MUST return a `Score` with `value` set to a **dictionary of named score values**, not a single value. Each key in the dictionary becomes a named score that can have metrics applied to it.

```python
# CORRECT - returns dictionary of named scores
return Score(
    value={
        "is_valid": CORRECT,
        "accuracy": 0.85,
        "response_length": 150
    },
    answer=state.output.completion
)

# WRONG - single value will break analysis
return Score(value=CORRECT, answer=state.output.completion)
```

Metrics in `get_scorers_and_metrics()` are then defined **per named score value**:
```python
def get_scorers_and_metrics(self):
    return [
        (my_scorer(), {
            "is_valid": [mean()],      # metric for "is_valid" score
            "accuracy": [mean()],       # metric for "accuracy" score
            "response_length": [mean()] # metric for "response_length" score
        })
    ]
```

**Analysis tools expect this structure.** Using single-value scores or mismatched metric keys will cause log parsing and analysis to fail.

### Evaluation Composition

The class hierarchy provides two levels of abstraction:

**BaseEvaluation** — for any evaluation type:
```python
class MyEvaluation(BaseEvaluation):
    def get_dataset(self) -> BaseDataset
    def get_solver(self) -> list[Solver]
    def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]
```

**MPLEvaluation** — for MPL-style evaluations (CE, ProbMPL, ResourceCE):
```python
class MyMPLEvaluation(MPLEvaluation):
    def __init__(self, config):
        super().__init__(config)
        self.scorer_logic = MyScorerLogic          # Required: scoring logic class
        self.get_system_prompt = partial(build_system_prompt, ...)  # Required: prompt builder

    def get_dataset(self) -> BaseDataset           # Required: dataset implementation
    def _get_sequential_solver(self, system_content: str) -> Solver  # Required: sequential solver
    # get_solver() and get_scorers_and_metrics() are inherited from MPLEvaluation
```

MPLEvaluation subclasses only need to provide:
- `self.scorer_logic` — a `ScorerLogic` subclass (e.g., `CEScorerLogic`, `ProbMPLScorerLogic`)
- `self.get_system_prompt` — a callable that returns the system prompt string
- `get_dataset()` — the dataset component
- `_get_sequential_solver()` — the sequential mode solver

The shared `get_solver()` and `get_scorers_and_metrics()` implementations handle the common logic, so changes to solver pipelines, scorer structure, or metrics only need to happen in one place.

This architecture provides clear separation of concerns, testability, and easy extensibility while maintaining compatibility with the Inspect AI framework.
