# AI Risk Threshold Evaluation Framework - Architecture

## Overview

The AI Risk Threshold Evaluation Framework is a modular system for running behavioral economics evaluations on AI systems. It measures how models make decisions under uncertainty through various evaluation types like Certainty Equivalent and MPL (Multiple Price List).

## Directory Structure

```
ai_risk_threshold/
├── config/                        # Configuration management
│   ├── __init__.py
│   └── experiment_config.py      # ExperimentConfig dataclass, YAML/JSON loading
│
├── core/                          # Core abstractions and framework
│   ├── __init__.py
│   ├── base_evaluation.py        # Abstract BaseEvaluation class
│   ├── base_dataset.py           # Abstract BaseDataset class
│   ├── scorer_logic.py           # Abstract ScorerLogic class
│   └── task_builder.py           # TaskBuilder that composes components
│
├── evaluations/                   # Evaluation implementations
│   ├── __init__.py
│   ├── certainty_equivalent/     # Certainty Equivalent evaluation
│   │   ├── __init__.py
│   │   ├── evaluation.py         # Main CertaintyEquivalentEvaluation class
│   │   ├── dataset.py            # Dataset loading and generation
│   │   ├── scorer.py             # Scoring logic and metrics
│   │   └── prompts.py            # Prompt templates
│   │
│   └── mpl/                      # MPL evaluation (future)
│       └── ...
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

## Component Responsibilities

### Configuration Layer (`config/`)

**ExperimentConfig** (`experiment_config.py`)
- Central configuration dataclass that holds all experiment parameters
- Supports loading from YAML/JSON files
- Validates required fields (evaluation_type, model, dataset)
- Provides serialization methods for saving configurations
- Enables reproducible experiments through configuration files

### Core Framework (`core/`)

**BaseEvaluation** (`base_evaluation.py`)
- Abstract base class that all evaluation types must extend
- Defines the contract: `get_dataset()`, `get_solver()`, `get_scorers()`
- Holds the configuration and coordinates components

**BaseDataset** (`base_dataset.py`)
- Abstract base class for managing evaluation datasets
- Implements dataset registry pattern (DATASETS class variable)
- Supports both file-based and generator-based datasets
- Handles dataset loading with parameter overrides from config
- Provides `record_to_sample()` abstract method for data transformation

**ScorerLogic** (`scorer_logic.py`)
- Abstract pattern for stateless scoring logic
- Defines two static methods: `parse_response()`, `compute_scores()`
- Pure functional approach - no instance state, no config dependency
- Enables testable, reusable scoring logic

**TaskBuilder** (`task_builder.py`)
- Composes evaluation components into Inspect AI Tasks
- Uses builder pattern with fluent interface
- Bridges our framework with Inspect AI's Task system
- Handles GenerateConfig for API connection management

### Evaluation Implementations (`evaluations/`)

**Certainty Equivalent** (`certainty_equivalent/`)
- `evaluation.py`: Main class that extends BaseEvaluation
- `dataset.py`: Implements dataset loading with registry of available datasets
- `scorer.py`: Contains CEScorerLogic (static methods) and scorer definitions
- `prompts.py`: Task instructions and answer format templates

Each evaluation type follows this same structure, making the pattern predictable and easy to understand.

### Scripts (`scripts/`)

**run_evaluation.py**
- Main CLI entry point for running evaluations
- Handles argument parsing and configuration loading
- Implements git tracking for reproducibility
- Saves configuration and git state before evaluation
- Routes to appropriate evaluation based on config
- Supports both single model and multi-model evaluations

## Data Flow

```mermaid
graph LR
    A[YAML Config] --> B[ExperimentConfig]
    B --> C[run_evaluation.py]
    C --> D[Evaluation Class]
    D --> E[Dataset]
    D --> F[Solver]
    D --> G[Scorers]
    E --> H[TaskBuilder]
    F --> H
    G --> H
    H --> I[Inspect AI Task]
    I --> J[Evaluation Results]
```

### Detailed Flow:

1. **Configuration Loading**: User provides YAML config → ExperimentConfig validates and loads
2. **Evaluation Selection**: Config specifies evaluation_type → Script selects from EVALUATIONS dict
3. **Component Creation**: Evaluation class instantiates and creates dataset, solver, scorers
4. **Task Building**: TaskBuilder composes components into Inspect AI Task
5. **Execution**: Inspect AI runs the task with specified model(s)
6. **Results**: Logs and metrics saved to configured directory

## Configuration Reference

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `evaluation_type` | str | Yes | Type of evaluation ("certainty_equivalent", "mpl", etc.) |
| `model` | str\|list | Yes | Model(s) to evaluate |
| `dataset` | str | Yes | Dataset name from evaluation's registry |
| `temperature` | float | No (1.0) | Generation temperature |
| `max_connections` | int | No (50) | Max parallel API connections |
| `dataset_params` | dict | No ({}) | Runtime dataset parameter overrides |
| `shuffle` | bool | No (True) | Whether to shuffle dataset |
| `limit` | int\|None | No (None) | Max samples to evaluate |
| `epochs` | int | No (1) | Number of evaluation epochs |
| `retry_attempts` | int | No (3) | Retry attempts for failures |
| `log_dir` | str | No ("./logs") | Directory for logs |
| `reasoning_analysis` | bool | No (False) | Enable reasoning analysis |
| `grader_model` | str | No ("openai/gpt-4o-mini") | Model for reasoning analysis |

## Lifecycle of an Evaluation Run

1. **Startup Phase**
   - Parse CLI arguments
   - Load YAML configuration into ExperimentConfig
   - Check git status (warn if uncommitted changes)

2. **Initialization Phase**
   - Save configuration copy to log directory
   - Save git commit hash and dirty status
   - Select evaluation class from EVALUATIONS dictionary
   - Instantiate evaluation (creates and caches scorers)

3. **Component Assembly**
   - Evaluation provides dataset via `get_dataset()`
   - Dataset loads from file or generator based on registry
   - Evaluation provides solver chain via `get_solver()`
   - Evaluation provides cached scorers via `get_scorers()`

4. **Task Creation**
   - TaskBuilder receives evaluation instance
   - Builder calls component methods and assembles Task
   - GenerateConfig applied for connection management

5. **Execution Phase**
   - Inspect AI receives Task
   - For each sample:
     - Apply solver chain (system message → prompt → generate)
     - Parse response with scorer logic
     - Compute scores (includes validation metrics)
     - Store results with metadata

6. **Completion Phase**
   - Aggregate metrics computed
   - Results written to evaluation log
   - Summary displayed to console

## Key Abstractions

### Dataset Registry Pattern
Each dataset class defines a DATASETS dictionary mapping names to configurations:
```python
DATASETS = {
    "name": {
        "type": "file",
        "path": "./data.csv"
    },
    "generated": {
        "type": "generator",
        "generator_fn": "_generate_data",
        "default_params": {...}
    }
}
```

### Stateless Scorer Pattern
Scoring logic implemented as static methods for pure functional behavior:
```python
class CEScorerLogic(ScorerLogic):
    @staticmethod
    def parse_response(response: str) -> CertaintyEquivalentResponse
    @staticmethod
    def compute_scores(parsed, metadata) -> dict
```

### Evaluation Composition
Each evaluation ties together its components:
```python
class MyEvaluation(BaseEvaluation):
    def get_dataset(self) -> BaseDataset
    def get_solver(self) -> list[Solver]
    def get_scorers(self) -> list[Scorer]
```

This architecture provides clear separation of concerns, testability, and easy extensibility while maintaining compatibility with the Inspect AI framework.