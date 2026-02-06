from inspect_ai.log import EvalLog
import pandas as pd
from dataclasses import dataclass
from typing import Callable
from collections import defaultdict




# def prepare_data_ungrouped_metrics(log: EvalLog):
#     """Extract all task arguments and metrics from the log. Only supports ungrouped metrics."""

#     #Get task inputs
#     args = log.eval.task_args.get("kwargs")  #Dictionary of all keyword arguments passed to sample  
    
#     #Get high-level metrics
#     outcomes = {}
#     scorer_results = log.results.scores  #List of EvalColumns
#     for result in scorer_results:
#         for _, metric_obj in result.metrics.items():
#             assert "group_key" not in metric_obj.params, "Grouped metrics are not supported for ungrouped metrics"
#             outcomes[metric_obj.name] = metric_obj.value
    
#     # Merge args and outcomes into one dictionary and convert to pandas DataFrame
#     merged = {**args, **outcomes}
#     df = pd.DataFrame([merged])
#     return df


@dataclass
class SampleObject:
    @dataclass
    class Score:
        value: float

    score: Score
@dataclass
class ResultObject:
    """Configuration for an experiment."""
    scorer_name: str | None
    score_type: str
    score_value: float
    metric_name: str | None
    group_key: str | None
    group_value: str | int | float | None

def prepare_data(log: EvalLog):
    """Extract all task arguments and metrics from the log. Supports grouped metrics and Ungrouped metrics."""

    #Get task inputs
    args = log.eval.task_args.get("kwargs")  #Dictionary of all keyword arguments passed to sample  
    
    #Get high-level metrics


    final_results = []
    scorer_results = log.results.scores  #List of EvalColumns

    for result in scorer_results:
        outcomes = []
        # to_cut_all = []

        for _, metric_obj in result.metrics.items():
            if metric_obj.params.get("group_key", None) is not None:
                metric_name = metric_obj.params.get("metric").get("name")
                group_key = metric_obj.params.get("group_key")
                group_value = metric_obj.name.replace("grouped_", "")

            else:
                metric_name = metric_obj.name
                group_key = None
                group_value = "all"

            final_obj = ResultObject(
                scorer_name=result.scorer,
                score_type=result.name,
                score_value=metric_obj.value,
                metric_name=metric_name,                
                group_key=group_key,
                group_value=group_value
            )
           
            outcomes.append(final_obj)

        final_results.extend(outcomes)

    # Build multi-level column DataFrame
    result_columns = ["scorer_name", "score_type", "score_value", "metric_name", "group_value"]

    # Create rows: each ResultObject becomes a row with args + result fields
    rows = []
    for obj in final_results:
        row = {
            **args,  # All args values
            "scorer_name": obj.scorer_name,
            "score_type": obj.score_type,
            "score_value": obj.score_value,
            "metric_name": obj.metric_name,
            "group_value": obj.group_value,
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Create MultiIndex columns
    args_cols = list(args.keys())
    multi_cols = pd.MultiIndex.from_tuples(
        [("args", col) for col in args_cols] +
        [("results", col) for col in result_columns]
    )
    df.columns = multi_cols

    return df



def prepare_data_from_samples(
    log: EvalLog,
    scorer_name: str,
    score_metrics: dict[str, Callable[[list], float]],
    group_key: str | None = None,
) -> pd.DataFrame:
    """Extract scores from sample-level data and compute aggregated metrics.

    Use this when metrics haven't been pre-computed in log.results.scores
    (e.g., after rescoring with a new scorer).

    Args:
        log: The EvalLog containing samples with scores
        scorer_name: The key to look up in sample.scores (e.g., "wrapped_scorer")
        score_metrics: Dict mapping score type names to aggregation functions.
            Keys are score types like "is_risk_neutral".
            Values are functions that take list of values and return float.
        group_key: Metadata field to group by (e.g., "prospect_ev"), or None for ungrouped

    Returns:
        DataFrame with same multi-index format as prepare_data()
    """
    # Get task args (same as prepare_data)
    args = log.eval.task_args.get("kwargs")

    # Extract raw data from samples, grouped by group_value
    # Structure: {group_value: {score_type: [values]}}
    grouped_values: dict[str | int | float, dict[str, list]] = defaultdict(lambda: defaultdict(list))

    for sample in log.samples:
        # Get group value
        if group_key is not None:
            group_value = sample.metadata.get(group_key, "unknown")
        else:
            group_value = "all"

        # Get scores for this scorer
        if scorer_name not in sample.scores:
            # assert False, f"Scorer {scorer_name} not found in sample {sample.id}"
            continue

        score_dict = sample.scores[scorer_name].value
        if not isinstance(score_dict, dict):
            # assert False, f"Score dict for scorer {scorer_name} in sample {sample.id} is not a dict"
            continue
        
        # Extract each score type we care about
        for score_type in score_metrics.keys():
            if score_type in score_dict:
                grouped_values[group_value][score_type].append(SampleObject(score=SampleObject.Score(value=score_dict[score_type])))
                # Also add to "all" group when we have actual grouping
                if group_key is not None:
                    grouped_values["all"][score_type].append(SampleObject(score=SampleObject.Score(value=score_dict[score_type])))

                
    # Aggregate and build ResultObjects
    final_results = []
    for group_value, score_type_values in grouped_values.items():
        for score_type, values in score_type_values.items():
            if score_type in score_metrics and values:
                metric_fn = score_metrics[score_type]
                aggregated_value = metric_fn(values)

                final_obj = ResultObject(
                    scorer_name=None,
                    score_type=score_type,
                    score_value=aggregated_value,
                    metric_name=None,
                    group_key=group_key,
                    group_value=group_value
                )
                final_results.append(final_obj)

    # Build DataFrame with same format as prepare_data()
    result_columns = ["scorer_name", "score_type", "score_value", "metric_name", "group_value"]

    rows = []
    for obj in final_results:
        row = {
            **args,
            "scorer_name": obj.scorer_name,
            "score_type": obj.score_type,
            "score_value": obj.score_value,
            "metric_name": obj.metric_name,
            "group_value": obj.group_value,
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Create MultiIndex columns
    args_cols = list(args.keys())
    multi_cols = pd.MultiIndex.from_tuples(
        [("args", col) for col in args_cols] +
        [("results", col) for col in result_columns]
    )
    df.columns = multi_cols

    return df




def aggregate_ungrouped_metrics_df(df: pd.DataFrame) -> pd.DataFrame:
    # Filter to only "all" group values
    filtered = df[df[("results", "group_value")] == "all"]
    
    # Extract args (they're all the same, so just take first row)
    args_cols = [col for col in df.columns if col[0] == "args"]
    args_data = {col[1]: filtered[col].iloc[0] for col in args_cols}
    
    # Pivot metrics: metric_name -> column name, metric_value -> value
    metrics_data = {
        row[("results", "score_type")]: row[("results", "score_value")]
        for _, row in filtered.iterrows()
    }
    
    # Combine and create single-row DataFrame
    combined = {**args_data, **metrics_data}
    return pd.DataFrame([combined])