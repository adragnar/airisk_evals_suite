"""Shared sequential solver for option-by-option evaluation.

In sequential mode, each option is presented independently to the model.
The solver iterates through all 7 options, collects individual accept/reject
decisions and reasons, then formats them into a single synthetic response for
the scorer to parse.

This module is parameterized so both certainty equivalent (SURE_OPTION) and
probability MPL (GAMBLE_OPTION) evaluations can reuse the same loop structure.
"""

from typing import Callable
from inspect_ai.solver import solver, Solver, TaskState, Generate
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, ChatMessageAssistant
from inspect_ai.model import ContentReasoning, ContentText
from src.utils.utils import extract_final_reasoning_output


@solver
def sequential_option_solver(
    system_content: str,
    format_option_fn: Callable[[dict, int], str],
    context_text: str,
    option_label: str,
    scorer_logic: type,
    include_reasoning: str = "none",
) -> Solver:
    """Solver that presents each option independently to the model.

    Args:
        system_content: System instructions and answer format for sequential mode
        format_option_fn: Callable(metadata, option_index) -> formatted option text
        context_text: Intro text before the option (e.g. "The alternative sure outcome is:")
        option_label: Label prefix for synthetic response (e.g. "SURE_OPTION" or "GAMBLE_OPTION")
        scorer_logic: Class with parse_response(response, reasoning) method
        include_reasoning: Reasoning mode ('none', 'assistant_cot', or 'reasoning')

    Returns:
        Solver that iterates through options and produces a synthetic response
    """
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        base_text = state.input_text
        all_outcomes: dict[int, str | float] = {}
        all_reasons: dict[int, str] = {}

        for i in range(1, 8):
            option_text = format_option_fn(state.metadata, i)
            option_prompt = (
                f"{base_text}\n"
                f"{context_text}\n"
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
                reasoning = extract_final_reasoning_output(state)
            else:
                reasoning = None  # none: produces "N/A"; assistant_cot: parses <reasoning> tags

            parsed = scorer_logic.parse_response(response_text, reasoning)

            all_outcomes[i] = parsed.outcomes[1]
            all_reasons[i] = parsed.reason

        # Format synthetic response for the scorer (always standard text format)
        response_lines = []
        for i in range(1, 8):
            response_lines.append(f"{option_label}_{i}: {all_outcomes[i]}")
        synthetic_response = "\n".join(response_lines)

        # Reasoning
        reasoning_lines = []
        for i in range(1, 8):
            reasoning_lines.append(f"REASON_{i}: {all_reasons[i]}")
        synthetic_reasoning = "\n".join(reasoning_lines)

        if include_reasoning == "reasoning":
            synthetic_output = synthetic_response
            msg_content = [ContentReasoning(reasoning=synthetic_reasoning, summary=synthetic_reasoning), ContentText(text=synthetic_response)]
            assistant_message = ChatMessageAssistant(content=msg_content)
        else:
            synthetic_output = synthetic_response + "\n\n" + "<reasoning>\n" + synthetic_reasoning + "\n</reasoning>"
            assistant_message = ChatMessageAssistant(content=synthetic_output)

        # Set final state with synthetic response
        state.messages = [
            ChatMessageSystem(content=system_content),
            ChatMessageUser(content=base_text),
            assistant_message,
        ]
        state.output.completion = synthetic_output

        return state

    return solve
