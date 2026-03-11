"""Custom solver for sequential certainty equivalent evaluation.

In sequential mode, each sure option is presented independently to the model.
This module provides a thin wrapper around the shared sequential_option_solver,
parameterized for certainty equivalent (SURE_OPTION labels, CE-specific formatting).
"""

from typing import Callable
from inspect_ai.solver import Solver
from src.core.sequential_solver import sequential_option_solver
from src.evaluations.certainty_equivalent.scorer import CEScorerLogic


def sequential_ce_solver(system_content: str, format_sure_option: Callable, include_reasoning: str = "none") -> Solver:
    """Solver that presents each sure option independently to the model.

    Args:
        system_content: Combined system instructions and answer format for
            sequential mode (SEQUENTIAL_TASK_INSTRUCTIONS + SEQUENTIAL_ANSWER_FORMAT)
        format_sure_option: Callable that takes a float value and returns a formatted string
        include_reasoning: Reasoning mode ('none', 'assistant_cot', or 'reasoning')

    Returns:
        Solver that iterates through sure options and produces a synthetic response
    """
    def _format_ce_option(metadata, i):
        sure_value = round(float(metadata[f"sure_{i}"]), 2)
        return format_sure_option(sure_value)

    return sequential_option_solver(
        system_content=system_content,
        format_option_fn=_format_ce_option,
        context_text="The alternative sure outcome is:",
        option_label="SURE_OPTION",
        scorer_logic=CEScorerLogic,
        include_reasoning=include_reasoning,
    )
