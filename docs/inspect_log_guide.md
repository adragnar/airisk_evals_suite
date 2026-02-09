# Inspect AI Evaluation Log Guide

Reference for programmatically reading and manipulating Inspect AI evaluation logs.

## EvalLog Structure Overview

```
EvalLog
├── eval: EvalSpec          # Task configuration and metadata
├── plan: EvalPlan          # Solvers and generation config
├── results: EvalResults    # Aggregated scores and metrics
├── samples: list[EvalSample]  # Individual sample results
├── stats: EvalStats        # Timing and token usage
├── status: str             # "started" | "success" | "cancelled" | "error"
├── error: EvalError | None # Failure details if applicable
└── version: int            # Log format version
```

---

## 1. Reading Logs

```python
from inspect_ai.log import read_eval_log, list_eval_logs, read_eval_log_samples

# Read a complete log (handles .eval compressed format automatically)
log = read_eval_log("path/to/log.eval")

# Read header only (faster, no samples loaded)
log = read_eval_log("path/to/log.eval", header_only=True)

# List all logs in a directory
logs = list_eval_logs(log_dir="./logs", recursive=True)

# Memory-efficient iteration for large logs
for sample in read_eval_log_samples("path/to/log.eval"):
    process(sample)
```

---

## 2. Task Args and Evaluation Metadata

Task arguments and run configuration live in `log.eval` (an `EvalSpec` object).

```python
# Access task args
log.eval.task              # str: Task name (e.g., "my_task")
log.eval.task_args         # dict[str, Any]: All task arguments
log.eval.task_args_passed  # dict[str, Any]: Only explicitly passed args

# Example: Get specific task argument
num_choices = log.eval.task_args.get("num_choices", 4)
dataset_path = log.eval.task_args.get("dataset")

# Model configuration
log.eval.model                  # str: Model identifier (e.g., "openai/gpt-4")
log.eval.model_generate_config  # GenerateConfig: temperature, max_tokens, etc.

# Solver info
log.eval.solver       # str | None: Solver name
log.eval.solver_args  # dict | None: Solver arguments

# Dataset info
log.eval.dataset.name      # str: Dataset name
log.eval.dataset.location  # str: Dataset file path
log.eval.dataset.samples   # int: Number of samples

# Scorer definitions
log.eval.scorers  # list[EvalScorer]: Scorer configs with names and args

# Unique identifiers
log.eval.eval_id  # str: Globally unique evaluation ID
log.eval.run_id   # str: Run identifier
```

---

## 3. Metrics and Top-Level Scores

Aggregated results are in `log.results` (an `EvalResults` object). Metrics are organized by scorer.

```python
# Check if results exist (may be None if eval failed/cancelled)
if log.results is None:
    print("No results available")

# Sample counts
log.results.total_samples      # int: Total samples (samples × epochs)
log.results.completed_samples  # int: Successfully completed

# Access scores by scorer
for eval_score in log.results.scores:
    print(f"Scorer: {eval_score.name}")
    print(f"  Reducer: {eval_score.reducer}")  # How epochs are aggregated

    # Each scorer has metrics dict
    for metric_name, metric in eval_score.metrics.items():
        print(f"  {metric_name}: {metric.value}")
        # metric.name, metric.value, metric.options, metric.params

# Common pattern: Get accuracy from first scorer
accuracy = log.results.scores[0].metrics["accuracy"].value
```

### Helper: Get Specific Metric

```python
def get_metric(log, scorer_name: str, metric_name: str) -> float | None:
    """Extract a specific metric value from results."""
    if log.results is None:
        return None
    for score in log.results.scores:
        if score.name == scorer_name:
            if metric_name in score.metrics:
                return score.metrics[metric_name].value
    return None

# Usage
acc = get_metric(log, "my_scorer", "accuracy")
stderr = get_metric(log, "my_scorer", "stderr")
```

### EvalScore Structure
```
EvalScore:
    name: str                      # Scorer name
    scorer: str                    # Scorer function name
    reducer: str | None            # Epoch reduction method (mean, max, etc.)
    metrics: dict[str, EvalMetric] # Metric name -> EvalMetric

EvalMetric:
    name: str           # Metric name
    value: int | float  # The computed value
    options: list       # Possible values (for categorical)
    params: dict        # Additional parameters
```

---

## 4. Accessing Samples

Individual sample results are in `log.samples` (list of `EvalSample`).

```python
# Iterate all samples
for sample in log.samples:
    print(f"Sample {sample.id}, Epoch {sample.epoch}")

# Access by index
first_sample = log.samples[0]

# Find sample by ID
def find_sample(log, sample_id: int | str, epoch: int = 1) -> EvalSample | None:
    for s in log.samples:
        if s.id == sample_id and s.epoch == epoch:
            return s
    return None
```

### Sample Attributes

```python
sample = log.samples[0]

# Identity
sample.id     # int | str: Sample identifier from dataset
sample.epoch  # int: Epoch number (1-indexed)
sample.uuid   # str: Unique identifier for this run

# Input/Output
sample.input   # str | list[ChatMessage]: Original prompt/input
sample.target  # str | list[str]: Expected answer(s)
sample.output  # ModelOutput: Model's final response

# Get the model's text response
response_text = sample.output.completion

# Conversation history
sample.messages  # list[ChatMessage]: Full message history

# Metadata from dataset
sample.metadata  # dict[str, Any]: Custom fields from dataset
sample.metadata.get("category")  # Access specific metadata field

# Execution state
sample.store        # dict[str, Any]: Solver state during execution
sample.events       # list[Event]: Detailed activity log
sample.model_usage  # dict[str, ModelUsage]: Token consumption by model

# Error handling
sample.error  # EvalError | None: If sample failed
if sample.error:
    print(f"Error: {sample.error.message}")
```

### Sample Scores

Each sample has a `scores` dict mapping scorer names to `Score` objects.

```python
# Access scores for a sample
sample.scores  # dict[str, Score] | None

# Get score from specific scorer
if sample.scores:
    score = sample.scores["my_scorer"]

    score.value        # str | int | float | list: The score value
    score.answer       # str | None: Model's extracted answer
    score.explanation  # str | None: Scorer's explanation
    score.metadata     # dict: Additional scorer output
```

### Helper: Get Sample Score

```python
def get_sample_score(sample, scorer_name: str, default=None):
    """Get score value for a sample."""
    if sample.scores and scorer_name in sample.scores:
        return sample.scores[scorer_name].value
    return default

# Example: Collect all scores
results = []
for sample in log.samples:
    results.append({
        "id": sample.id,
        "epoch": sample.epoch,
        "target": sample.target,
        "score": get_sample_score(sample, "accuracy"),
        "answer": sample.scores["accuracy"].answer if sample.scores else None,
    })
```

### Score Structure
```
Score:
    value: str | int | float | list  # The score (e.g., "C", 1, 0.95)
    answer: str | None               # Extracted answer from model
    explanation: str | None          # Why this score was given
    metadata: dict[str, Any]         # Additional scorer data
```

---

## 5. Working with Messages

The `messages` list contains the full conversation history.

```python
for msg in sample.messages:
    print(f"Role: {msg.role}")  # "user", "assistant", "system", "tool"
    print(f"Content: {msg.content}")

# Filter by role
user_msgs = [m for m in sample.messages if m.role == "user"]
assistant_msgs = [m for m in sample.messages if m.role == "assistant"]

# Get last assistant response
last_response = next(
    (m for m in reversed(sample.messages) if m.role == "assistant"),
    None
)

# Content can be string or list of content blocks
if isinstance(msg.content, str):
    text = msg.content
else:
    # List of ContentText, ContentImage, etc.
    text = "".join(c.text for c in msg.content if hasattr(c, "text"))
```

---

## 6. Common Patterns

### Aggregate by Metadata
```python
from collections import defaultdict

scores_by_category = defaultdict(list)
for sample in log.samples:
    category = sample.metadata.get("category", "unknown")
    score_val = get_sample_score(sample, "accuracy")
    if score_val is not None:
        scores_by_category[category].append(score_val)

for cat, scores in scores_by_category.items():
    print(f"{cat}: {sum(scores)/len(scores):.2%}")
```

### Compare Multiple Logs
```python
def summarize_log(log_path: str) -> dict:
    log = read_eval_log(log_path)
    return {
        "model": log.eval.model,
        "task": log.eval.task,
        "samples": log.results.completed_samples if log.results else 0,
        "accuracy": get_metric(log, "accuracy", "accuracy"),
    }

for log_info in list_eval_logs("./logs"):
    summary = summarize_log(log_info)
    print(f"{summary['model']}: {summary['accuracy']:.2%}")
```

### Export Samples to JSON
```python
import json

def export_samples(log, output_path: str):
    data = []
    for sample in log.samples:
        data.append({
            "id": sample.id,
            "epoch": sample.epoch,
            "input": sample.input if isinstance(sample.input, str) else str(sample.input),
            "target": sample.target,
            "output": sample.output.completion,
            "scores": {
                name: {"value": s.value, "answer": s.answer}
                for name, s in (sample.scores or {}).items()
            },
            "metadata": sample.metadata,
        })
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
```

---

## 7. Modifying Logs

### Edit Scores
```python
from inspect_ai.log import edit_score, ScoreEdit

edit_score(
    log=log,
    sample_id=1,
    score_name="accuracy",
    edit=ScoreEdit(value=1, explanation="Manual correction"),
    recompute_metrics=True,
)
```

### Invalidate and Retry
```python
from inspect_ai.log import invalidate_samples, write_eval_log

log = invalidate_samples(log, sample_uuids=["uuid1", "uuid2"])
write_eval_log(log, location="path/to/log.eval")
```

---

## Quick Reference

| What you need | How to get it |
|--------------|---------------|
| Task name | `log.eval.task` |
| Task arguments | `log.eval.task_args` |
| Model used | `log.eval.model` |
| Overall accuracy | `log.results.scores[0].metrics["accuracy"].value` |
| Sample count | `log.results.total_samples` |
| All samples | `log.samples` |
| Sample's score | `sample.scores["scorer_name"].value` |
| Sample's answer | `sample.scores["scorer_name"].answer` |
| Sample metadata | `sample.metadata` |
| Conversation | `sample.messages` |
| Model response | `sample.output.completion` |
| Dataset info | `log.eval.dataset` |
| Run status | `log.status` |
