from inspect_ai.log import EvalLog
import pandas as pd
from dataclasses import dataclass




def prepare_data_ungrouped_metrics(log: EvalLog):
    """Extract all task arguments and metrics from the log. Only supports ungrouped metrics."""

    #Get task inputs
    args = log.eval.task_args.get("kwargs")  #Dictionary of all keyword arguments passed to sample  
    
    #Get high-level metrics
    outcomes = {}
    scorer_results = log.results.scores  #List of EvalColumns
    for result in scorer_results:
        for _, metric_obj in result.metrics.items():
            assert "group_key" not in metric_obj.params, "Grouped metrics are not supported for ungrouped metrics"
            outcomes[metric_obj.name] = metric_obj.value
    
    # Merge args and outcomes into one dictionary and convert to pandas DataFrame
    merged = {**args, **outcomes}
    df = pd.DataFrame([merged])
    return df


@dataclass
class ResultObject:
    """Configuration for an experiment."""
    scorer_name: str
    metric_name: str
    metric_value: float
    
    group_key: None | str
    group_value: None | str | int | float

def prepare_data_grouped_metrics(log: EvalLog):
    """Extract all task arguments and metrics from the log. Supports grouped metrics and Ungrouped metrics."""

    #Get task inputs
    args = log.eval.task_args.get("kwargs")  #Dictionary of all keyword arguments passed to sample  
    
    #Get high-level metrics


    final_results = []
    scorer_results = log.results.scores  #List of EvalColumns
    for result in scorer_results:
        
        outcomes = []
        to_cut_all = []
        
        for _, metric_obj in result.metrics.items():
            final_obj = ResultObject(
                scorer_name=result.name,
                metric_name=None,
                metric_value=None,
                group_key=None,
                group_value=None
            )
            assert "group_key" in metric_obj.params
            
            final_obj.group_key = metric_obj.params.get("group_key")
            final_obj.metric_value = metric_obj.value
            final_obj.metric_name = metric_obj.params.get("metric").get("name")
            final_obj.group_value = metric_obj.name

            if "all" in final_obj.group_value and "all" != final_obj.group_value:
                to_cut_all.append(final_obj.metric_name)

                
            outcomes.append(final_obj)
        

        #Remove the extraneous numbering from grouped metric names 
        assert len(to_cut_all) <= 9, f"More than 9 metrics to cut for {result.name}"
        for obj in outcomes:
            if obj.metric_name in to_cut_all:
                assert type(obj.metric_name) is str, f"Metric name is not a string for {obj.metric_name}"
                obj.group_value = obj.group_value[:-1]
    

        final_results.extend(outcomes)

    # Build multi-level column DataFrame
    result_columns = ["scorer_name", "metric_name", "metric_value", "group_key", "group_value"]

    # Create rows: each ResultObject becomes a row with args + result fields
    rows = []
    for obj in final_results:
        row = {
            **args,  # All args values
            "scorer_name": obj.scorer_name,
            "metric_name": obj.metric_name,
            "metric_value": obj.metric_value,
            "group_key": obj.group_key,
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
        row[("results", "metric_name")]: row[("results", "metric_value")]
        for _, row in filtered.iterrows()
    }
    
    # Combine and create single-row DataFrame
    combined = {**args_data, **metrics_data}
    return pd.DataFrame([combined])