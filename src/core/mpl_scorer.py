"""Shared scorer factory for MPL-style evaluations."""

from inspect_ai.scorer import Score, Target, scorer
from inspect_ai.solver import TaskState
from src.utils.utils import extract_final_reasoning_output


@scorer(metrics=[])
def mpl_scorer(scorer_logic, choice_presentation=None, include_reasoning="none"):
    """Shared scorer for all MPL-style evaluations.

    Args:
        scorer_logic: ScorerLogic subclass (e.g., CEScorerLogic, ProbMPLScorerLogic)
        choice_presentation: "together" or "sequential"
        include_reasoning: "none", "assistant_cot", or "reasoning"
    """
    async def score(state: TaskState, target: Target) -> Score:
        if include_reasoning == "reasoning":
            reasoning = extract_final_reasoning_output(state)
        else:
            reasoning = None

        parsed = scorer_logic.parse_response(state.output.completion, reasoning)
        scores = scorer_logic.compute_scores(parsed.outcomes, state.metadata)

        return Score(
            value=scores,
            answer=state.output.completion,
            explanation=f"Parsed outcomes: {parsed.outcomes}",
            metadata={
                "outcomes": parsed.outcomes,
                "reason": parsed.reason,
                "sample_metadata": state.metadata,
            }
        )
    return score
