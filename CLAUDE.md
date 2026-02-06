# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AI Risk Threshold Evaluation Framework - A modular system for running behavioral economics evaluations on AI systems to measure how models make decisions under uncertainty through evaluations like Certainty Equivalent and MPL (Multiple Price List).

## Important: Dependency Management with uv

This project uses `uv` for dependency management. **ALL Python commands must be run through `uv run`** to ensure dependencies are properly resolved. The virtual environment managed by `uv` contains all required packages including inspect-ai, anthropic, openai, and other dependencies. This applies for pytest as well

**Always use `uv run python` instead of `python` directly.**

## Key Commands

### Setup and Installation
```bash
# Initial setup (if not already done)
./setup.sh

# Install/sync dependencies using uv
uv sync
```

### Running Evaluations

#### Single Evaluation
```bash
uv run python -m src.scripts.run_evaluation \
  --evaluation_type certainty_equivalent \
  --model openai/gpt-4o-mini \
  --dataset cerequiv_midpoint \
  --temperature 1.0 \
  --epochs 3 \
  --log_dir ./logs/my_experiment \
  --choice_presentation together
```

#### Batch Experiments
```bash
# Test mode (uses ./logs/test directory)
./experiments/test_config.sh test

# Production experiment
./experiments/test_config.sh experiment_name
```

Note: The experiment shell scripts already handle `uv run` internally, so they can be executed directly.

### Running Tests
```bash
# Run specific test file
uv run python -m pytest tests/test_prepare_data_from_samples.py

# Run all tests
uv run python -m pytest tests/
```

## Architecture Overview

The framework follows a modular pattern with clear separation of concerns:

### Core Abstractions (`src/core/`)
- **BaseEvaluation**: Abstract class that all evaluation types extend. Defines the contract for `get_dataset()`, `get_solver()`, and `get_scorers_and_metrics()`.
- **BaseDataset**: Manages evaluation datasets with a registry pattern. Supports both file-based and generator-based datasets.
- **ScorerLogic**: Stateless scoring logic with static methods `parse_response()` and `compute_scores()`.
- **task_builder.py**: Contains `build_task()` function and `EVALUATIONS` registry that bridges the framework with Inspect AI.

### Evaluation Implementation Pattern (`src/evaluations/`)
Each evaluation type (e.g., `certainty_equivalent/`) follows this structure:
- `evaluation.py`: Main class extending BaseEvaluation
- `dataset.py`: Dataset loading with registry of available datasets
- `scorer.py`: ScorerLogic implementation and scorer definitions
- `solver.py`: Custom solvers (if needed)
- `prompts.py`: Task instructions and formatting functions

### Configuration (`src/config/`)
- **ExperimentConfig**: Central dataclass holding all experiment parameters, created from CLI arguments

### Entry Points (`src/scripts/`)
- **run_evaluation.py**: Main CLI entry point that routes to appropriate evaluation based on `--evaluation_type`

## Critical Implementation Details

### Scorer Return Format
Scorers MUST return a dictionary of named score values:
```python
return Score(
    value={
        "is_valid": CORRECT,
        "accuracy": 0.85,
        "response_length": 150
    },
    answer=state.output.completion
)
```

### Invalid Score Handling
Use `DEFAULT_NAN` (np.nan) for invalid/unparseable scores with cascade invalidation:
```python
from src.core.scorer_logic import DEFAULT_NAN

if scores["is_output_valid"] == INCORRECT:
    for key in scores:
        if key != "is_output_valid":
            scores[key] = DEFAULT_NAN
```

### Dataset Registry Pattern
Datasets are registered in each evaluation's dataset.py:
```python
DATASETS = {
    "name": {
        "type": "file",
        "path": "./dataset_files/data.csv"
    },
    "generated": {
        "type": "generator",
        "generator_fn": my_generator_function,
        "required_params": ["param1", "param2"]
    }
}
```

## Adding New Evaluations

1. Create new directory under `src/evaluations/your_evaluation/`
2. Implement required files following the pattern above
3. Register in `EVALUATIONS` dict in `src/core/task_builder.py`
4. Add evaluation-specific CLI parameters if needed

## Experiment Management

Experiments are tracked in numbered directories under `logs/`:
- `logs/1_baseline/` - First experiment
- `logs/2_temperature_sweep/` - Second experiment
- `logs/test/` - Test mode directory

Each experiment directory contains:
- `git_status.txt` - Git commit and dirty status
- `run_script.sh` - Copy of experiment script for reproducibility
- Inspect AI evaluation logs

## Environment Variables

Create `.env` file with API keys:
```
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
```

## Common Evaluation Parameters

- `--evaluation_type`: Type of evaluation (e.g., "certainty_equivalent")
- `--model`: Model to evaluate (e.g., "openai/gpt-4o-mini")
- `--dataset`: Dataset name from evaluation's registry
- `--temperature`: Generation temperature (typically 0.0-2.0)
- `--epochs`: Number of evaluation runs
- `--log_dir`: Directory for logs
- `--choice_presentation`: How options are presented ("together" or "sequential") - CE specific
- `--code_formatting`: Format for options ("standard" or "json") - CE specific
- `--dataset_params`: JSON string of dataset parameter overrides