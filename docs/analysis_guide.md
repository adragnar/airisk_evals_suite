# Parsing Experiment Logs

All data processing functions are in `src/utils/load_inspect_log.py`.

## Functions

| Function | Use Case |
|----------|----------|
| `prepare_data_ungrouped_metrics(log)` | Logs with only ungrouped metrics |
| `prepare_data_grouped_metrics(log)` | Logs with grouped (or mixed) metrics |
| `aggregate_ungrouped_metrics_df(df)` | Convert grouped DataFrame to flat format |

## Output Formats

**Ungrouped metrics:** Flat DataFrame with one column per arg + one column per metric.

**Grouped metrics:** Multi-level DataFrame:
- Level 1 (`args`): All task arguments
- Level 2 (`results`): `scorer_name`, `metric_name`, `metric_value`, `group_key`, `group_value`

## Assumptions

1. All relevant arguments are passed to the Task Builder as kwargs
2. No two metrics from different scorers share the same name
3. For grouped metrics, `group_key` and `group_value` are `None` for ungrouped metrics
4. `"all"` is always a valid group value (enforced by Inspect AI) — required for `aggregate_ungrouped_metrics_df`

## Example Usage

```python
from inspect_ai.log import list_eval_logs, read_eval_log
from src.utils.load_inspect_log import (
    prepare_data_ungrouped_metrics,
    prepare_data_grouped_metrics,
    aggregate_ungrouped_metrics_df
)

log = read_eval_log("path/to/log.json")

# For ungrouped metrics
df = prepare_data_ungrouped_metrics(log)

# For grouped metrics
df = prepare_data_grouped_metrics(log)
df_flat = aggregate_ungrouped_metrics_df(df)  # Filter to "all" group only
```
