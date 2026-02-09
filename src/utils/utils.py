from inspect_ai.solver import  TaskState
from inspect_ai.model import ContentReasoning


def extract_reasoning_output(state: TaskState) -> str | None:
    """Extract the reasoning output of a model response from the Taskstate after the solver has run"""
    reasoning_output = ""
    for choice in state.output.choices:
        for msg in choice.message.content:
            if isinstance(msg, ContentReasoning):
                assert reasoning_output == "", "Only one reasoning output is allowed"
                reasoning_output += msg.reasoning + "\n"

    return reasoning_output if reasoning_output != "" else None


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
    