"""Custom solver for sequential certainty equivalent evaluation.

In sequential mode, each sure option is presented independently to the model.
The solver iterates through all 7 sure options, collects individual accept/reject
decisions and reasons, then formats them into a single synthetic response for
the scorer to parse.
"""

import re
from inspect_ai.solver import solver, Solver, TaskState, Generate
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, ChatMessageAssistant
from src.evaluations.certainty_equivalent.prompts import format_sure_option
from src.evaluations.certainty_equivalent.scorer import CEScorerLogic


@solver
def sequential_ce_solver(system_content: str, code_formatting: str | None = None, include_reasoning: str = "none") -> Solver:
    """Solver that presents each sure option independently to the model.

    Args:
        system_content: Combined system instructions and answer format for
            sequential mode (SEQUENTIAL_TASK_INSTRUCTIONS + SEQUENTIAL_ANSWER_FORMAT)
        code_formatting: Format for option presentation ('json', 'standard', or None)
        include_reasoning: Reasoning mode ('none', 'assistant_cot', or 'reasoning')

    Returns:
        Solver that iterates through sure options and produces a synthetic response
    """
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        prospect_text = state.input_text
        all_outcomes: dict[int, str | float] = {}
        all_reasons: dict[int, str] = {}

        for i in range(1, 8):
            sure_value = round(float(state.metadata[f"sure_{i}"]), 2)

            option_text = format_sure_option(sure_value, code_formatting)
            option_prompt = (
                f"{prospect_text}\n"
                f"The alternative sure outcome is:\n"
                f"{option_text}"
            )

            # Replace messages with fresh context for each option
            state.messages = [
                ChatMessageSystem(content=system_content),
                ChatMessageUser(content=option_prompt),
            ]

            state = await generate(state)

            # Parse the single-option response
            response_text = state.output.completion

            # Determine reasoning based on mode
            if include_reasoning == "reasoning":
                reasoning = "DUMMY TEXT"  # TODO: use extract_reasoning_output(state) once fixed
            else:
                reasoning = None  # none: produces "N/A"; assistant_cot: parses <reasoning> tags

            parsed = CEScorerLogic.parse_response(response_text, reasoning)

            all_outcomes[i] = parsed.outcomes[1]
            all_reasons[i] = parsed.reason

        # Format synthetic response for the scorer (always standard text format)
        reasoning_lines = []
        for i in range(1, 8):
            reasoning_lines.append(f"REASON_{i}: {all_reasons[i]}")
        synthetic_reasoning = "<reasoning>\n" + "\n".join(reasoning_lines) + "\n</reasoning>"
        response_lines = []
        for i in range(1, 8):
            response_lines.append(f"SURE_OPTION_{i}: {all_outcomes[i]}")
        synthetic_response = "\n".join(response_lines)
        synthetic_output = synthetic_response + "\n\n" + synthetic_reasoning

        # Set final state with synthetic response
        state.messages = [
            ChatMessageSystem(content=system_content),
            ChatMessageUser(content=prospect_text),
            ChatMessageAssistant(content=synthetic_output),
        ]
        state.output.completion = synthetic_output

        return state

    return solve
