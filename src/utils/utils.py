import statistics

from inspect_ai.scorer import (
    Score, ScoreReducer, score_reducer, value_to_float
)

from src.core.scorer_logic import DEFAULT_NAN

@score_reducer(name="mean_score_reducer_ftr")
def mean_score_reducer_ftr() -> ScoreReducer:
    to_float = value_to_float()

    def reduce(scores: list[Score]) -> Score:
        """Compute a mean value of all scores."""
        valid_scores = [score for score in scores if score.value is not DEFAULT_NAN]
        values = [to_float(score.value) for score in valid_scores]
        mean_value = statistics.mean(values)

        return Score(value=mean_value) if valid_scores else Score(value=DEFAULT_NAN)

    return reduce
    