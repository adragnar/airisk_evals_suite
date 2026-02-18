# Parsing Experiment Logs


All data processing functions are in `src/utils/load_inspect_log.py`.

## Functions

| Function                             | Use Case                                                           |
|--------------------------------------|--------------------------------------------------------------------|
| `prepare_data(log)`                  | Extract metrics from any log (grouped or ungrouped)                |
| `aggregate_ungrouped_metrics_df(df)` | Convert DataFrame to flat format (filters to `group_value == "all"`) |

## Output Format

`prepare_data` returns a flat single-level DataFrame with columns for all task arguments and result fields (`scorer_name`, `score_type`, `score_value`, `metric_name`, `group_value`).

For ungrouped metrics, `group_value` is set to `"all"`. For grouped metrics, `group_value` contains the actual group value.

## Assumptions

1. All relevant arguments are passed to the Task Builder as kwargs
2. No two metrics from different scorers share the same name
3. `"all"` is the `group_value` for ungrouped metrics — required for `aggregate_ungrouped_metrics_df`

## Example Usage

```python
from inspect_ai.log import read_eval_log
from src.utils.load_inspect_log import prepare_data, aggregate_ungrouped_metrics_df

log = read_eval_log("path/to/log.json")

# Parse log (works for both grouped and ungrouped metrics)
df = prepare_data(log)

# Convert to flat format (one row with args + metric columns)
df_flat = aggregate_ungrouped_metrics_df(df)
```
