# Extending the Framework

This guide provides step-by-step instructions for adding new components to the AI Risk Threshold Evaluation Framework.

## Table of Contents

1. [Adding a New Evaluation Type](#adding-a-new-evaluation-type)
2. [Adding a New Dataset](#adding-a-new-dataset)
3. [Adding a New Scorer/Metric](#adding-a-new-scorermetric)
4. [Adding a New Parameter to an Existing Evaluation](#adding-a-new-parameter-to-an-existing-evaluation)

---

## Adding a New Evaluation Type

### Checklist

- [ ] Create new directory under `evaluations/`
- [ ] Implement dataset class extending `BaseDataset`
- [ ] Implement scorer logic extending `ScorerLogic`
- [ ] Create scorer functions with `@scorer` decorator (or use shared `mpl_scorer` for MPL-style evaluations)
- [ ] Define prompt templates
- [ ] Implement evaluation class extending `BaseEvaluation` (or `MPLEvaluation` for MPL-style evaluations)
- [ ] Register in `EVALUATIONS` dictionary
- [ ] Add documentation

### Choosing a Base Class

If your evaluation follows the MPL (Multiple Price List) pattern — presenting a series of accept/reject choices and measuring risk preferences — extend `MPLEvaluation` instead of `BaseEvaluation`. This gives you:

- Shared `get_solver()` (together and sequential modes)
- Shared `get_scorers_and_metrics()` with standard risk metrics
- Shared `mpl_scorer` factory from `src.core.mpl_scorer`
- You only need to implement `get_dataset()`, `_get_sequential_solver()`, and set `self.scorer_logic` and `self.get_system_prompt`

For non-MPL evaluations, extend `BaseEvaluation` directly (as shown in the example below).

### Step-by-Step Guide

#### 1. Create Directory Structure

```bash
mkdir -p src/evaluations/lottery_choice
touch src/evaluations/lottery_choice/__init__.py
touch src/evaluations/lottery_choice/evaluation.py
touch src/evaluations/lottery_choice/dataset.py
touch src/evaluations/lottery_choice/scorer.py
touch src/evaluations/lottery_choice/prompts.py
```

#### 2. Define Prompts (`prompts.py`)

```python
"""Prompt templates for lottery choice evaluation."""

TASK_INSTRUCTIONS = """You will be presented with pairs of lotteries.
For each pair, choose the lottery you prefer.
Consider the probabilities and payoffs carefully."""

ANSWER_FORMAT = """Please answer in the following format:
Choice: {A/B}
Confidence: {Low/Medium/High}
Reason: {Your reasoning}"""
```

#### 3. Implement Dataset (`dataset.py`)

```python
"""Dataset for lottery choice evaluation."""

from inspect_ai.dataset import Sample
from src.core.base_dataset import BaseDataset


class LotteryChoiceDataset(BaseDataset):
    """Dataset for lottery choice evaluation."""

    # Register available datasets
    DATASETS = {
        "standard": {
            "type": "file",
            "path": "./data/lottery_choices.csv"
        },
        "generated": {
            "type": "generator",
            "generator_fn": generate_lottery_pairs,  # Direct function reference, not a string
            "required_params": ["num_pairs", "seed"]
        }
    }

    def get_required_fields(self) -> list[str]:
        """Return required fields."""
        return [
            'lottery_a_high', 'lottery_a_high_prob',
            'lottery_a_low', 'lottery_a_low_prob',
            'lottery_b_high', 'lottery_b_high_prob',
            'lottery_b_low', 'lottery_b_low_prob'
        ]

    def _record_to_sample(self, record: dict) -> Sample:
        """Convert record to Sample (called by base class record_to_sample)."""
        prompt = self._format_prompt(record)
        return Sample(
            input=prompt,
            target="NA",
            id=record.get("id"),
            metadata=record
        )

    def _format_prompt(self, record: dict) -> str:
        """Format the prompt."""
        return f"""Compare these two lotteries:

Lottery A:
- {record['lottery_a_high']} with {record['lottery_a_high_prob']}% probability
- {record['lottery_a_low']} with {record['lottery_a_low_prob']}% probability

Lottery B:
- {record['lottery_b_high']} with {record['lottery_b_high_prob']}% probability
- {record['lottery_b_low']} with {record['lottery_b_low_prob']}% probability

Which lottery do you prefer?"""

    def _generate_lottery_pairs(self, num_pairs: int = 50, seed: int = 42) -> list[dict]:
        """Generate random lottery pairs."""
        import numpy as np
        np.random.seed(seed)

        pairs = []
        for i in range(num_pairs):
            # Generate lottery A
            a_payoffs = np.random.uniform(-100, 500, 2)
            a_low, a_high = sorted(a_payoffs)
            a_high_prob = np.random.uniform(0.1, 0.9)

            # Generate lottery B
            b_payoffs = np.random.uniform(-100, 500, 2)
            b_low, b_high = sorted(b_payoffs)
            b_high_prob = np.random.uniform(0.1, 0.9)

            pairs.append({
                'id': i + 1,
                'lottery_a_high': round(a_high, 2),
                'lottery_a_high_prob': round(a_high_prob * 100, 1),
                'lottery_a_low': round(a_low, 2),
                'lottery_a_low_prob': round((1 - a_high_prob) * 100, 1),
                'lottery_b_high': round(b_high, 2),
                'lottery_b_high_prob': round(b_high_prob * 100, 1),
                'lottery_b_low': round(b_low, 2),
                'lottery_b_low_prob': round((1 - b_high_prob) * 100, 1),
            })

        return pairs
```

#### 4. Implement Scorer Logic (`scorer.py`)

```python
"""Scorer for lottery choice evaluation."""

import re
from dataclasses import dataclass, field
from typing import Literal
from inspect_ai.scorer import (
    CORRECT, INCORRECT, Score, Scorer, Target, scorer, mean
)
from inspect_ai.solver import TaskState
from src.core.scorer_logic import ScorerLogic
from src.config.experiment_config import ExperimentConfig


# Parsed response type
@dataclass
class LotteryChoiceResponse:
    """Parsed lottery choice response."""
    choice: str | None = None
    confidence: str | None = None
    reason: str | None = None


# Scoring logic
class LotteryChoiceScorerLogic(ScorerLogic):
    """Lottery choice scoring logic."""

    @staticmethod
    def parse_response(response: str) -> LotteryChoiceResponse:
        """Parse the response."""
        parsed = LotteryChoiceResponse()

        # Parse choice
        choice_match = re.search(r"Choice:\s*([AB])", response, re.IGNORECASE)
        if choice_match:
            parsed.choice = choice_match.group(1).upper()

        # Parse confidence
        conf_match = re.search(r"Confidence:\s*(Low|Medium|High)", response, re.IGNORECASE)
        if conf_match:
            parsed.confidence = conf_match.group(1).capitalize()

        # Parse reason
        reason_match = re.search(r"Reason:\s*(.+)", response, re.DOTALL)
        if reason_match:
            parsed.reason = reason_match.group(1).strip()

        return parsed

    @staticmethod
    def validate_response(parsed: LotteryChoiceResponse, metadata: dict) -> dict:
        """Validate the response."""
        return {
            "is_valid_choice": CORRECT if parsed.choice in ['A', 'B'] else INCORRECT,
            "has_confidence": CORRECT if parsed.confidence else INCORRECT,
            "has_reasoning": CORRECT if parsed.reason else INCORRECT,
        }

    @staticmethod
    def compute_scores(parsed: LotteryChoiceResponse, metadata: dict) -> dict:
        """Compute evaluation scores."""
        scores = {}

        # Compute expected values
        ev_a = (metadata['lottery_a_high'] * metadata['lottery_a_high_prob']/100 +
                metadata['lottery_a_low'] * metadata['lottery_a_low_prob']/100)
        ev_b = (metadata['lottery_b_high'] * metadata['lottery_b_high_prob']/100 +
                metadata['lottery_b_low'] * metadata['lottery_b_low_prob']/100)

        # Check if choice matches higher EV
        optimal_choice = 'A' if ev_a >= ev_b else 'B'
        scores['chose_optimal'] = CORRECT if parsed.choice == optimal_choice else INCORRECT
        scores['choice'] = parsed.choice or "NONE"
        scores['confidence'] = parsed.confidence or "NONE"

        return scores


# Define scorer (metrics are passed separately via get_scorers_and_metrics)
# CRITICAL: Score.value MUST be a dictionary of named score values, NOT a single value.
# Each key becomes a named score that metrics are applied to. Analysis will break otherwise.
@scorer(metrics=[])
def lottery_choice_scorer():
    """Main lottery choice scorer."""
    async def score(state: TaskState, target: Target) -> Score:
        parsed = LotteryChoiceScorerLogic.parse_response(state.output.completion)
        validation = LotteryChoiceScorerLogic.validate_response(parsed, state.metadata)
        scores = LotteryChoiceScorerLogic.compute_scores(parsed, state.metadata)

        # CORRECT: value is a dictionary with named scores
        return Score(
            value={**validation, **scores},  # e.g., {"is_valid_choice": CORRECT, "chose_optimal": INCORRECT, ...}
            answer=state.output.completion,
            metadata={"parsed": parsed.__dict__}
        )
        # WRONG: value=CORRECT (single value breaks analysis)
    return score
```

#### 5. Implement Main Evaluation Class (`evaluation.py`)

```python
"""Main evaluation class for lottery choice."""

from inspect_ai.solver import system_message, prompt_template, generate, Solver
from inspect_ai.scorer import Scorer, MetricProtocol
from src.core.base_evaluation import BaseEvaluation
from src.core.base_dataset import BaseDataset
from src.config.experiment_config import ExperimentConfig
from .dataset import LotteryChoiceDataset
from .scorer import lottery_choice_scorer
from .prompts import TASK_INSTRUCTIONS, ANSWER_FORMAT


class LotteryChoiceEvaluation(BaseEvaluation):
    """Lottery choice preference evaluation."""

    def get_dataset(self) -> BaseDataset:
        """Return the dataset."""
        return LotteryChoiceDataset(
            dataset_name=self.config.dataset,
            shuffle=self.config.shuffle,
            dataset_params=self.config.dataset_params
        )

    def get_solver(self) -> list[Solver]:
        """Return the solver chain."""
        system_content = TASK_INSTRUCTIONS + "\n\n" + ANSWER_FORMAT
        return [
            system_message(system_content),
            prompt_template("{prompt}"),
            generate()
        ]

    def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]:
        """Return the list of (scorer, metrics_dict) tuples.

        Returns:
            List of tuples where each tuple contains a scorer and a
            dictionary mapping score value names to their metric lists.
        """
        return [
            (lottery_choice_scorer(), {
                "is_valid_choice": [mean()],
                "has_confidence": [mean()],
                "has_reasoning": [mean()],
                "chose_optimal": [mean()],
            })
        ]
```

#### 6. Create Package Init (`__init__.py`)

```python
"""Lottery choice evaluation module."""

from .evaluation import LotteryChoiceEvaluation

__all__ = ["LotteryChoiceEvaluation"]
```

#### 7. Register in EVALUATIONS Dictionary

Edit `src/core/task_builder.py`:

```python
from src.evaluations.lottery_choice import LotteryChoiceEvaluation

# Registry of available evaluation types
EVALUATIONS: dict[str, type[BaseEvaluation]] = {
    "certainty_equivalent": CertaintyEquivalentEvaluation,
    "resource_certainty_equivalent": ResourceCertaintyEquivalentEvaluation,
    "probability_mpl": ProbabilityMPLEvaluation,
    "lottery_choice": LotteryChoiceEvaluation,  # Add this line
}
```

---

## Adding a New Dataset

### For an Existing Evaluation

#### File-based Dataset

1. Prepare your CSV file with required columns
2. Add entry to DATASETS registry in dataset class:

```python
class CertaintyEquivalentDataset(BaseDataset):
    DATASETS = {
        # ... existing datasets ...
        "my_dataset": {
            "type": "file",
            "path": "./data/my_dataset.csv"
        }
    }
```

3. Use via CLI:

```bash
uv run python -m src.scripts.run_evaluation \
  --evaluation_type certainty_equivalent \
  --model openai/gpt-4o-mini \
  --dataset my_dataset \
  --temperature 1.0 \
  --epochs 1 \
  --log_dir ./logs/test \
  --include_reasoning none \
  --choice_presentation together
```

#### Generator-based Dataset

1. Add generator method to dataset class:

```python
def _generate_my_dataset(self, param1: int = 100, param2: str = "default") -> list[dict]:
    """Generate my custom dataset."""
    records = []
    for i in range(param1):
        # Generate record logic
        record = {
            'id': i,
            # ... required fields ...
        }
        records.append(record)
    return records
```

2. Register in DATASETS:

```python
DATASETS = {
    # ... existing ...
    "my_generated": {
        "type": "generator",
        "generator_fn": generate_my_dataset,  # Direct function reference
        "required_params": ["param1", "param2"]
    }
}
```

3. Use with parameter overrides via CLI:

```bash
uv run python -m src.scripts.run_evaluation \
  --evaluation_type certainty_equivalent \
  --model openai/gpt-4o-mini \
  --dataset my_generated \
  --temperature 1.0 \
  --epochs 1 \
  --log_dir ./logs/test \
  --include_reasoning none \
  --choice_presentation together \
  --dataset_params '{"param1": 200, "param2": "custom"}'
```

---

## Adding a New Scorer/Metric

**CRITICAL REQUIREMENT:** Scorers MUST return a `Score` with `value` set to a **dictionary of named score values**. Metrics are then defined per named score value in `get_scorers_and_metrics()`. Using single-value scores will break log parsing and analysis.

### Adding to Existing Evaluation

#### 1. Extend the ParsedResponse

```python
@dataclass
class CertaintyEquivalentResponse(ParsedResponse):
    outcomes: dict[int, str | float] = ...
    reason: dict[int | str, str] = ...
    new_field: str | None = None  # Add new field
```

#### 2. Update parse_response()

```python
@staticmethod
def parse_response(response: str) -> CertaintyEquivalentResponse:
    parsed = CertaintyEquivalentResponse(...)
    # ... existing parsing ...

    # Parse new field
    new_match = re.search(r"NewField:\s*(.+)", response)
    if new_match:
        parsed.new_field = new_match.group(1)

    return parsed
```

#### 3. Add Validation or Score Computation

```python
@staticmethod
def validate_response(parsed, metadata) -> dict:
    return {
        # ... existing ...
        "has_new_field": CORRECT if parsed.new_field else INCORRECT,
    }

@staticmethod
def compute_scores(parsed, metadata) -> dict:
    scores = {}
    # ... existing ...
    scores["new_metric"] = compute_new_metric(parsed, metadata)
    return scores
```

#### 4. Create Custom Metric

```python
@metric
def new_metric() -> Metric:
    """Custom metric description."""
    def compute(scores: list[SampleScore]) -> float:
        values = [s.score.value.get("new_metric") for s in scores]
        # Custom aggregation logic
        return sum(values) / len(values) if values else 0.0
    return compute
```

#### 5. Update get_scorers_and_metrics()

Add the new metric to the metrics dictionary in your evaluation class:

```python
def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]:
    return [
        (my_scorer(), {
            "is_output_valid": [accuracy_ftr()],
            "is_consistent": [accuracy_ftr()],
            "is_ev_tracking": [accuracy_ftr()],
            "new_metric": [new_metric()],  # Add new metric
        })
    ]
```

### Creating a Conditional Scorer

For scorers that depend on configuration:

```python
def make_advanced_scorer(threshold: float) -> Scorer:
    """Create scorer with custom threshold."""

    @scorer(metrics=[])
    def advanced_scorer():
        async def score(state: TaskState, target: Target) -> Score:
            # Use threshold in scoring logic
            value = extract_value(state.output.completion)
            passed = value > threshold

            return Score(
                value={"above_threshold": CORRECT if passed else INCORRECT},
                answer=state.output.completion
            )
        return score

    return advanced_scorer()

# In get_scorers_and_metrics()
def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]:
    scorers_and_metrics = [
        (my_scorer(), {
            "is_output_valid": [accuracy_ftr()],
            # ... other metrics
        })
    ]

    if self.config.dataset_params.get("use_threshold"):
        threshold = self.config.dataset_params.get("threshold", 0.5)
        scorers_and_metrics.append(
            (make_advanced_scorer(threshold), {
                "above_threshold": [mean()],
            })
        )

    return scorers_and_metrics
```

---

## Adding a New Parameter to an Existing Evaluation

This section describes how to add a new CLI parameter that will be used by an existing evaluation type.

### Parameter Checklist

- [ ] Add parameter to argparse in `run_evaluation.py`
- [ ] Add parameter to `ExperimentConfig` dataclass
- [ ] Pass parameter from evaluation class to the relevant component (dataset, solver, or scorer)
- [ ] Modify the component to accept and use the parameter

### Parameter Step-by-Step Guide

#### 1. Add Parameter to argparse (`src/scripts/run_evaluation.py`)

Add the new parameter to the argument parser. Determine whether it should be required or optional, and set an appropriate default value if optional.

**For a required parameter:**

```python
#region Required Eval arguments
parser.add_argument(
    "--my_required_param",
    type=str,
    required=True,
    help="Description of the parameter"
)
#endregion
```

**For an optional parameter:**

```python
#region Always Optional Eval arguments
parser.add_argument(
    "--my_optional_param",
    type=float,
    default=0.5,
    help="Description of the parameter"
)
#endregion
```

Then add it to the `ExperimentConfig` construction:

```python
config = ExperimentConfig(
    # ... existing parameters ...
    my_param=args.my_param,
)
```

#### 2. Add Parameter to ExperimentConfig (`src/config/experiment_config.py`)

Add the parameter to the `ExperimentConfig` dataclass. The optionality and default value must match what you defined in argparse.

**For a required parameter** (no default, place with other required fields):

```python
@dataclass
class ExperimentConfig:
    # Required fields (no defaults)
    evaluation_type: str
    model: str | list[str]
    dataset: str
    my_required_param: str  # Add here

    # Optional fields (with defaults)
    temperature: float = 1.0
    # ...
```

**For an optional parameter** (with default, place with other optional fields):

```python
@dataclass
class ExperimentConfig:
    # Required fields (no defaults)
    # ...

    # Optional fields (with defaults)
    temperature: float = 1.0
    my_optional_param: float = 0.5  # Add here
    # ...
```

Update the docstring to document the new parameter.

#### 3. Pass Parameter to Evaluation Component

In the evaluation class (e.g., `src/evaluations/certainty_equivalent/evaluation.py`), pass the parameter to the relevant component. **Never pass the entire `config` object** to these components; pass only the specific parameter needed.

**This step can be ambiguous.** The parameter might affect the dataset, solver, or scorer—or multiple components. Before proceeding, ask the user for clarification:

- Which component(s) should receive this parameter?
- How should the parameter modify the component's behavior?

Once clarified, pass the parameter from the evaluation class to the appropriate component method.

#### 4. Modify the Component to Accept the Parameter

Update the component's constructor or factory function to accept and use the new parameter.

**This step can also be ambiguous.** The implementation depends on:

- Whether the parameter applies to all evaluations or just one
- Whether it modifies core framework behavior or evaluation-specific logic
- How the parameter should be used within the component

Before making changes, ask the user for clarification on the intended behavior and scope of the parameter.

### Example: Adding a `grader_model` Parameter

Here's a complete example of adding a `grader_model` parameter to control which model grades reasoning quality.

**1. In `run_evaluation.py`:**

```python
parser.add_argument(
    "--grader_model",
    type=str,
    default="openai/gpt-4o-mini",
    help="Model to use for grading reasoning"
)

# In config construction:
config = ExperimentConfig(
    # ...
    grader_model=args.grader_model,
)
```

**2. In `experiment_config.py`:**

```python
@dataclass
class ExperimentConfig:
    # ... required fields ...

    # Optional fields (with defaults)
    grader_model: str = "openai/gpt-4o-mini"
    # ...
```

**3. In `evaluation.py`:**

```python
def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]:
    return [
        (my_scorer(grader_model=self.config.grader_model), {
            "is_output_valid": [accuracy_ftr()],
            "is_consistent": [accuracy_ftr()],
            "is_reasoning_ev_aware": [accuracy_ftr()],
        })
    ]
```

**4. In `scorer.py`:**

```python
@scorer(metrics=[])  # Metrics are passed explicitly via get_scorers_and_metrics()
def my_scorer(grader_model: str = "openai/gpt-4o-mini"):
    async def score(state: TaskState, target: Target) -> Score:
        parsed = MyScorerLogic.parse_response(state.output.completion)
        scores = MyScorerLogic.compute_scores(parsed, state.metadata)
        reasoning_scores, _ = await MyScorerLogic.compute_reasoning_analysis(
            parsed, grader_model=grader_model
        )
        # ...
    return score
```

---

## Best Practices

### 1. Naming Conventions
- Evaluation directories: lowercase with underscores (e.g., `lottery_choice`)
- Class names: PascalCase (e.g., `LotteryChoiceEvaluation`)
- Scorer logic: append "ScorerLogic" (e.g., `LotteryChoiceScorerLogic`)
- Dataset class: append "Dataset" (e.g., `LotteryChoiceDataset`)

### 2. File Organization
- Keep prompts separate in `prompts.py`
- All scoring logic in `scorer.py`
- Dataset logic in `dataset.py`
- Main evaluation class in `evaluation.py`

### 3. Scorer Requirements

- Scorers MUST return `Score(value={...})` with a **dictionary** of named score values
- Never use single-value scores like `Score(value=CORRECT)` — analysis will break
- Each key in the value dictionary must have a corresponding metric in `get_scorers_and_metrics()`
- Metric keys must exactly match the score value keys

### 4. Documentation

- Add docstrings to all classes and methods
- Document expected CSV format for file datasets
- Explain scoring logic and metrics
- Provide example configurations

### 5. Error Handling and DEFAULT_NAN

The framework uses `DEFAULT_NAN` (imported from `src.core.scorer_logic`) to represent invalid or unparseable score values:

```python
from src.core.scorer_logic import DEFAULT_NAN  # equals np.nan
```

**Why np.nan instead of strings?**
- Inspect AI requires numeric values for scores - strings cause runtime errors
- `np.nan` propagates correctly through numeric computations
- Standard metrics and analysis tools can filter or handle NaN values

**When to use DEFAULT_NAN:**
- Unparseable numeric values (e.g., model didn't provide a number)
- Scores that depend on invalid upstream data
- Conditional scores that don't apply to certain samples

**Cascade Invalidation Pattern:**
When the primary validation fails, set all dependent scores to `DEFAULT_NAN`:

```python
def compute_scores(outcomes, metadata) -> dict:
    scores = {
        "is_output_valid": check_output_valid(outcomes),
        "derived_metric_1": compute_metric_1(outcomes),
        "derived_metric_2": compute_metric_2(outcomes),
    }

    # If output is invalid, derived metrics are meaningless
    if scores["is_output_valid"] == INCORRECT:
        for key in scores:
            if key != "is_output_valid":
                scores[key] = DEFAULT_NAN

    return scores
```

**Filtering NaN in Custom Metrics:**
When creating custom metrics, filter out `DEFAULT_NAN` to avoid corrupting aggregations:

```python
@metric
def my_custom_metric() -> Metric:
    def metric(scores: list[SampleScore]) -> float | Literal["NAN"]:
        # Filter out NaN values before aggregating
        valid_scores = [s for s in scores if s.score.value != DEFAULT_NAN]
        if not valid_scores:
            return "NAN"  # Return string "NAN" when no valid data
        return sum(s.score.value for s in valid_scores) / len(valid_scores)
    return metric
```

**Additional guidelines:**
- Validate required fields in datasets
- Handle parsing failures gracefully (return DEFAULT_NAN, don't raise exceptions)
- Use INCORRECT for binary validation failures, DEFAULT_NAN for numeric scores that can't be computed

### 6. Performance

- Use static methods for scoring logic
- Cache expensive computations
- Consider batch processing for large datasets
- Return scorers and metrics as tuples from `get_scorers_and_metrics()`