from inspect_ai.solver import  TaskState
from inspect_ai.model import ContentReasoning, ContentText
from inspect_ai.scorer import Score, ScoreReducer, score_reducer, value_to_float
import statistics

from src.core.scorer_logic import DEFAULT_NAN


def extract_final_reasoning_output(state: TaskState) -> str | None:
    """Extract the reasoning output of a model response from the Taskstate after the solver has run"""
    reasoning_output = ""
    last_message = state.messages[-1]
    
    if type(last_message.content) == list:
        for msg in last_message.content:
            if isinstance(msg, ContentReasoning):
                if len(msg.reasoning.split(" ")) == 1:
                    reasoning_output += msg.summary + "\n"
                else:
                    reasoning_output += msg.reasoning + "\n"
    else:
        assert type(last_message.content) == ContentText, "Last message content is a ContentText"
        reasoning_output = None
    
    return reasoning_output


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
    