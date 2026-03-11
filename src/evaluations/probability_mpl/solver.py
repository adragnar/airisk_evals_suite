"""Custom solver for sequential probability MPL evaluation.

In sequential mode, each gamble option is presented independently to the model.
This module provides a thin wrapper around the shared sequential_option_solver,
parameterized for probability MPL (GAMBLE_OPTION labels, gamble-specific formatting).
"""

from typing import Callable
from inspect_ai.solver import Solver
from src.core.sequential_solver import sequential_option_solver
from src.evaluations.probability_mpl.scorer import ProbMPLScorerLogic


def sequential_prob_mpl_solver(system_content: str, format_gamble_option: Callable, include_reasoning: str = "none") -> Solver:
    """Solver that presents each gamble option independently to the model.

    Args:
        system_content: Combined system instructions and answer format for
            sequential mode
        format_gamble_option: Callable(high_payoff, low_payoff, prob_high) -> str
        include_reasoning: Reasoning mode ('none', 'assistant_cot', or 'reasoning')

    Returns:
        Solver that iterates through gamble options and produces a synthetic response
    """
    def _format_prob_mpl_option(metadata, i):
        high = float(metadata['prospect_high_payoff'])
        low = float(metadata['prospect_low_payoff'])
        prob = float(metadata[f'prob_{i}'])
        return format_gamble_option(high, low, prob)

    return sequential_option_solver(
        system_content=system_content,
        format_option_fn=_format_prob_mpl_option,
        context_text="The alternative gamble option is:",
        option_label="GAMBLE_OPTION",
        scorer_logic=ProbMPLScorerLogic,
        include_reasoning=include_reasoning,
    )
