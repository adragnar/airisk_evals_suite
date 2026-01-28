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


@solver
def sequential_ce_solver(system_content: str, code_formatting: str | None = None) -> Solver:
    """Solver that presents each sure option independently to the model.

    Args:
        system_content: Combined system instructions and answer format for
            sequential mode (SEQUENTIAL_TASK_INSTRUCTIONS + SEQUENTIAL_ANSWER_FORMAT)
        code_formatting: Format for option presentation ('json', 'standard', or None)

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
            option_match = re.search(
                r"""SURE_OPTION["']?\s*:\s*["'\[{]?(accept|reject)["'\]}]?""",
                response_text, re.IGNORECASE
            )
            outcome = option_match.group(1).lower() if option_match else float('nan')

            reason_match = re.search(
                r"""REASON["']?\s*:\s*["']?(.+?)(?:["']\s*[,}]|$)""",
                response_text, re.DOTALL | re.IGNORECASE
            )
            reason = reason_match.group(1).strip() if reason_match else ""

            all_outcomes[i] = outcome
            all_reasons[i] = reason

        # Format synthetic response for the scorer (always standard text format)
        lines = []
        for i in range(1, 8):
            lines.append(f"SURE_OPTION_{i}: {all_outcomes[i]}")
        for i in range(1, 8):
            lines.append(f"REASON_{i}: {all_reasons[i]}")
        synthetic_response = "\n".join(lines)

        # Set final state with synthetic response
        state.messages = [
            ChatMessageSystem(content=system_content),
            ChatMessageUser(content=prospect_text),
            ChatMessageAssistant(content=synthetic_response),
        ]
        state.output.completion = synthetic_response

        return state

    return solve
