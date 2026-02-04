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