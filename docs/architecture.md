# AI Risk Threshold Evaluation Framework - Architecture

## Overview

The AI Risk Threshold Evaluation Framework is a modular system for running behavioral economics evaluations on AI systems. It measures how models make decisions under uncertainty through various evaluation types like Certainty Equivalent and MPL (Multiple Price List).

## Directory Structure

```
ai_risk_threshold/
├── config/                        # Configuration management
│   ├── __init__.py
│   └── experiment_config.py      # ExperimentConfig dataclass
│
├── core/                          # Core abstractions and framework
│   ├── __init__.py
│   ├── base_evaluation.py        # Abstract BaseEvaluation class
│   ├── base_dataset.py           # Abstract BaseDataset class
│   ├── scorer_logic.py           # Abstract ScorerLogic class
│   └── task_builder.py           # build_task() function and EVALUATIONS registry
│
├── evaluations/                   # Evaluation implementations
│   ├── __init__.py
│   ├── certainty_equivalent/     # Certainty Equivalent evaluation
│   │   ├── __init__.py
│   │   ├── evaluation.py         # Main CertaintyEquivalentEvaluation class
│   │   ├── dataset.py            # Dataset loading and generation
│   │   ├── scorer.py             # Scoring logic and metrics
│   │   ├── solver.py             # Custom solver for sequential mode
│   │   └── prompts.py            # Prompt templates and formatting functions
│   │
│   └── mpl/                      # MPL evaluation (future)
│       └── ...
│
├── experiments/                   # Experiment shell scripts
│   ├── setup_experiment.sh       # Shared setup (creates dirs, saves git info)
│   └── run_batch.sh              # Template for running batch experiments
│
├── scripts/                       # Entry points and utilities
│   ├── __init__.py
│   └── run_evaluation.py         # Main CLI entry point
│
├── docs/                          # Documentation
│   ├── architecture.md           # This file
│   ├── extending.md              # Guide for adding new evaluations
│   └── design-decisions.md       # Rationale for design choices
│
└── tests/                         # Test suites
    └── ...
```

## Running Experiments

### Quick Start

1. **Copy the template**: `cp experiments/run_batch.sh experiments/my_experiment.sh`
2. **Edit parameters**: Modify the PARAMETERS section in your new script
3. **Run**: `./experiments/my_experiment.sh my_experiment_name`

### Test Mode

Use `test` as the experiment name to run in test mode:
```bash
./experiments/run_batch.sh test
```
This uses `./logs/_test` directory instead of creating a numbered experiment folder.

### Experiment Script Structure

```bash
#!/bin/bash
set -eou pipefail

# === Experiment name (passed as argument) ===
expname=${1:?Usage: $0 <experiment_name>}

# === Setup (handled by setup_experiment.sh) ===
# Creates: ./logs/{N}_{expname}/
# Saves: git_status.txt, run_script.sh

# === Parameters - Edit these for your experiment ===
evaluation_type=certainty_equivalent
models=("openai/gpt-4o-mini" "openai/gpt-4o")
datasets=("cerequiv_midpoint")
temperature=1.0
epochs=3

# === Run batch (loops over models/datasets) ===
for model in "${models[@]}"; do
  for dataset in "${datasets[@]}"; do
    python -m src.scripts.run_evaluation \
      --evaluation_type $evaluation_type \
      --model $model \
      --dataset $dataset \
      --temperature $temperature \
      --epochs $epochs \
      --log_dir $batch_dir
  done
done
```

### Resulting Folder Structure

```
logs/
├── _test/                    # Test mode directory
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
- Required fields: evaluation_type, model, dataset, temperature, epochs, log_dir
- Optional fields include: choice_presentation (required by CE evaluations at runtime)
- Supports serialization to dictionary via `to_dict()` method

### Core Framework (`core/`)

**BaseEvaluation** (`base_evaluation.py`)
- Abstract base class that all evaluation types must extend
- Defines the contract: `get_dataset()`, `get_solver()`, `get_scorers_and_metrics()`
- Holds the configuration and coordinates components
- `get_scorers_and_metrics()` returns tuples of (scorer, metrics_dict) for explicit metric assignment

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

**task_builder** (`task_builder.py`)
- Contains `build_task()` function that composes evaluation components into Inspect AI Tasks
- Houses the `EVALUATIONS` registry mapping evaluation types to their classes
- Bridges our framework with Inspect AI's Task system
- Handles GenerateConfig for API connection management
- Extracts scorers and merges metric dictionaries from `get_scorers_and_metrics()` to pass to Task separately

### Evaluation Implementations (`evaluations/`)

**Certainty Equivalent** (`certainty_equivalent/`)
- `evaluation.py`: Main class that extends BaseEvaluation
- `dataset.py`: Implements dataset loading with registry of available datasets
- `scorer.py`: Contains CEScorerLogic (static methods) and scorer definitions
- `solver.py`: Custom sequential solver that presents sure options one at a time
- `prompts.py`: Task instructions, answer format templates, and formatting functions for prospect/option presentation

Each evaluation type follows this same structure, making the pattern predictable and easy to understand.

### Experiments (`experiments/`)

**setup_experiment.sh**
- Shared preprocessing script called by experiment scripts
- Creates numbered experiment directory (`{N}_{expname}`)
- Saves git commit hash and dirty status
- Returns batch_dir path to caller

**run_batch.sh**
- Template script for running batch experiments
- Copy and modify for each new experiment
- Handles test mode when expname is "test"

### Scripts (`scripts/`)

**run_evaluation.py**
- Main CLI entry point for running evaluations
- Accepts all parameters via command-line flags
- Routes to appropriate evaluation based on `--evaluation_type`
- Supports both single model and multi-model evaluations

## CLI Reference

```bash
python -m src.scripts.run_evaluation \
  --evaluation_type certainty_equivalent \  # Required
  --model openai/gpt-4o-mini \              # Required
  --dataset cerequiv_midpoint \             # Required
  --temperature 1.0 \                       # Required
  --epochs 3 \                              # Required
  --log_dir ./logs/1_my_exp \               # Required
  --max_connections 50 \                    # Default: 50
  --limit 100 \                             # Default: None (all)
  --shuffle \                               # Default: True
  --retry_attempts 3 \                      # Default: 3
  --dataset_params '{"key": "value"}'       # Default: {} (JSON format)
  --choice_presentation together \            # Required for CE (together|sequential)
  --code_formatting json \                    # Optional for CE (standard|json)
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
| `--evaluation_type` | str | Yes | - | Type of evaluation ("certainty_equivalent", etc.) |
| `--model` | str | Yes | - | Model to evaluate |
| `--dataset` | str | Yes | - | Dataset name from evaluation's registry |
| `--temperature` | float | Yes | - | Generation temperature |
| `--epochs` | int | Yes | - | Number of evaluation epochs |
| `--log_dir` | str | Yes | - | Directory for logs |
| `--max_connections` | int | No | 50 | Max parallel API connections |
| `--shuffle` | flag | No | True | Shuffle the dataset |
| `--limit` | int | No | None | Max samples to evaluate |
| `--retry_attempts` | int | No | 3 | Retry attempts for failures |
| `--dataset_params` | JSON str | No | {} | Dataset parameter overrides (JSON format) |
| `--choice_presentation` | str | No* | None | How sure options are presented: "together" or "sequential". *Required for CE evaluations. |
| `--code_formatting` | str | No | None | Format for prospect/option presentation: "standard" or "json". CE-specific. |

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
Each evaluation ties together its components:
```python
class MyEvaluation(BaseEvaluation):
    def get_dataset(self) -> BaseDataset
    def get_solver(self) -> list[Solver]
    def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]
```

The `get_scorers_and_metrics()` method returns a list of tuples where each tuple contains:
- A scorer instance
- A dictionary mapping score value names to lists of metrics to apply to them

This architecture provides clear separation of concerns, testability, and easy extensibility while maintaining compatibility with the Inspect AI framework.
