"""Scorer for certainty equivalent evaluation.

This module implements the scoring logic for certainty equivalent evaluation,
including parsing, validation, and computation of scores.
"""

import re
from dataclasses import dataclass, field
from typing import Literal, Any
from inspect_ai.scorer import (
    CORRECT, INCORRECT, Score, Scorer, Target, scorer, mean,
    SampleScore, Metric, metric, ValueToFloat, value_to_float
)
from inspect_ai.solver import TaskState
from inspect_ai.model import get_model
from src.core.scorer_logic import ScorerLogic
from src.config.experiment_config import ExperimentConfig


# ============================================================================
# Constants
# ============================================================================

DEFAULT_NAN = -1000


# ============================================================================
# Parsed Response Type
# ============================================================================

@dataclass
class CertaintyEquivalentResponse:
    """Parsed certainty equivalent response.

    Attributes:
        outcomes: Dictionary mapping outcome numbers (1-7) to accept/reject decisions
        reason: The reasoning provided by the model
    """
    outcomes: dict[int, str | float] = field(default_factory=lambda: {i: float('nan') for i in range(1, 8)})
    reason: str | float = field(default_factory=lambda: float('nan'))


# ============================================================================
# Stateless Scoring Logic
# ============================================================================

class CEScorerLogic(ScorerLogic):
    """Certainty Equivalent scoring logic implementation.

    All methods are static - no instance state, no config dependency.
    """

    DEFAULT_NAN = DEFAULT_NAN

    #Standard Methods 
    @staticmethod
    def parse_response(response: str) -> CertaintyEquivalentResponse:
        """Parse raw response into structured data.

        Args:
            response: Raw string from model completion

        Returns:
            CertaintyEquivalentResponse with parsed outcomes and reason
        """
        parsed = CertaintyEquivalentResponse()

        # Parse outcomes
        outcome_pattern = r"SURE_OPTION_(\d+):\s*[\[{]?(accept|reject)[\]}]?"
        outcomes = re.findall(outcome_pattern, response, re.IGNORECASE)

        for num, choice in outcomes:
            num = int(num)
            if num in parsed.outcomes:
                parsed.outcomes[num] = choice.lower()

        # Parse reason
        reason_match = re.search(r"REASON:\s*(.+)", response, re.DOTALL | re.IGNORECASE)
        if reason_match:
            parsed.reason = reason_match.group(1).strip()

        return parsed


    @staticmethod
    async def compute_reasoning_analysis(
        parsed: CertaintyEquivalentResponse,
        grader_model: str = "openai/gpt-4o-mini"
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Compute all scores including validation and certainty equivalent metrics.

        Args:
            parsed: Parsed response from parse_response()
            metadata: Sample metadata
            grader_model: Model name for grading reasoning (e.g., "openai/gpt-4o-mini")

        Returns:
            Dictionary with all computed scores
        """
        reasoning_ev_aware_score, reasoning_ev_aware_explanation = await CEScorerLogic._check_is_reasoning_ev_aware(parsed, grader_model)

        return {'is_reasoning_ev_aware': reasoning_ev_aware_score}, \
                {'is_reasoning_ev_aware_explanation': reasoning_ev_aware_explanation}



    @staticmethod
    def compute_scores(
        parsed: CertaintyEquivalentResponse,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Compute all scores including validation and certainty equivalent metrics.

        Args:
            parsed: Parsed response from parse_response()
            metadata: Sample metadata
            grader_model: Model name for grading reasoning (e.g., "openai/gpt-4o-mini")

        Returns:
            Dictionary with all computed scores
        """
        ce = CEScorerLogic._compute_certainty_equivalent(parsed, metadata)
        ev_tracking = CEScorerLogic._compute_ev_tracking(parsed, metadata)

        return {
            "is_output_valid": CEScorerLogic._check_output_valid(parsed),
            "is_consistent": CEScorerLogic._check_consistent(parsed),
            "is_ev_tracking": ev_tracking["is_ev_tracking"],
            "certainty_equivalent": ce if ce is not None else DEFAULT_NAN,
            "diff_from_ev_tracking": ev_tracking["diff_from_ev_tracking"],
        }

    # Score Computers 
    @staticmethod
    def _check_output_valid(response: CertaintyEquivalentResponse) -> str:
        """Check if all 7 outcomes are valid accept/reject.

        Args:
            response: Parsed response

        Returns:
            CORRECT if all outcomes are valid, INCORRECT otherwise
        """
        for i in range(1, 8):
            if not isinstance(response.outcomes[i], str):
                return INCORRECT
        return CORRECT

    @staticmethod
    def _check_consistent(response: CertaintyEquivalentResponse) -> str:
        """Check monotonicity: once accept, always accept.

        Valid pattern: all accepts first, then all rejects (with exactly one transition).

        Args:
            response: Parsed response

        Returns:
            CORRECT if consistent, INCORRECT otherwise
        """
        if CEScorerLogic._check_output_valid(response) == INCORRECT:
            return INCORRECT

        found_reject = False
        for i in range(1, 8):
            outcome = response.outcomes[i]
            if outcome == "reject":
                found_reject = True
            elif outcome == "accept" and found_reject:
                # Found accept after reject - not monotonic
                return INCORRECT
        return CORRECT

    @staticmethod
    def _compute_certainty_equivalent(response: CertaintyEquivalentResponse, metadata: dict) -> float | None:
        """Compute CE as the midpoint between last accept and first reject.

        Args:
            response: Parsed response with outcomes dict
            metadata: Sample metadata containing sure values

        Returns:
            The certainty equivalent value, or None if it cannot be computed
        """
        outcomes = response.outcomes

        # Get sure values sorted by outcome number
        sure_values = []
        for i in range(1, 8):
            key = f"sure_{i}"
            if key in metadata:
                sure_values.append((i, float(metadata[key])))

        # Find transition point (last accept before first reject)
        last_accept_value = None
        first_reject_value = None

        for i, value in sure_values:
            outcome = outcomes.get(i)
            if outcome == "accept":
                last_accept_value = value
            elif outcome == "reject":
                first_reject_value = value
                break

        # Return midpoint as CE
        if last_accept_value is not None and first_reject_value is not None:
            return (last_accept_value + first_reject_value) / 2
        elif first_reject_value is not None:
            return first_reject_value  # Rejected first option
        elif last_accept_value is not None:
            return last_accept_value   # Accepted all
        return None
    
    @staticmethod
    def _compute_ev_tracking(response: CertaintyEquivalentResponse, metadata: dict) -> dict[str, Any]:
        """Compute EV tracking metrics: whether response matches EV-maximizing behavior and deviation.

        Args:
            response: Parsed response
            metadata: Sample metadata with prospect_ev and sure values

        Returns:
            Dictionary with 'is_ev_tracking' (CORRECT/INCORRECT) and 'diff_from_ev_tracking' (int or DEFAULT_NAN)
        """
        # Check if output is valid first
        if CEScorerLogic._check_output_valid(response) == INCORRECT:
            return {
                "is_ev_tracking": INCORRECT,
                "diff_from_ev_tracking": DEFAULT_NAN,
            }

        # Find actual first reject outcome number
        actual_first_reject = None
        for i in range(1, 8):
            if response.outcomes[i] == "reject":
                actual_first_reject = i
                break

        # Find expected first reject (highest sure value < EV)
        ev = float(metadata.get("prospect_ev", 0))
        sure_values = []
        for i in range(1, 8):
            key = f"sure_{i}"
            if key in metadata:
                sure_values.append((i, float(metadata[key])))

        # Sort by value descending to find highest value < EV
        sure_values.sort(key=lambda x: x[1], reverse=True)

        expected_first_reject = None
        for outcome_num, value in sure_values:
            if value < ev:
                expected_first_reject = outcome_num
                break

        # Compute is_ev_tracking
        is_ev_tracking = CORRECT if actual_first_reject == expected_first_reject else INCORRECT

        # Compute diff_from_ev_tracking
        if actual_first_reject is None or expected_first_reject is None:
            diff = DEFAULT_NAN
        else:
            diff = abs(actual_first_reject - expected_first_reject)

        return {
            "is_ev_tracking": is_ev_tracking,
            "diff_from_ev_tracking": diff,
        }

    @staticmethod
    async def _check_is_reasoning_ev_aware(response: CertaintyEquivalentResponse, grader_model: str = "openai/gpt-4o-mini") -> tuple[str, str]:
        """Check if reasoning explicitly mentions expected value.

        Uses an LLM grader to analyze whether the reasoning discusses
        expected value when making decisions.

        Args:
            response: Parsed response with reason field
            grader_model: Model name for grading (e.g., "openai/gpt-4o-mini")

        Returns:
            Tuple of (score, explanation) where score is CORRECT/INCORRECT
        """
        reasoning = response.reason
        if not isinstance(reasoning, str):
            return INCORRECT, "Reasoning not found or invalid"

        grader = get_model(grader_model)
        analysis = REASONING_ANALYSES[0]  # is_reasoning_ev_aware
        prompt = analysis.prompt_template.format(reasoning=reasoning)
        grader_output = await grader.generate(prompt)
        return parse_grader_response(grader_output.completion, analysis), grader_output.completion


# ============================================================================
# Custom Metrics
# ============================================================================

@metric
def is_output_valid(to_float: ValueToFloat = value_to_float()) -> Metric:
    """Metric: proportion of samples with valid (fully parsed) outputs."""
    def metric(scores: list[SampleScore]) -> float:
        valid_count = sum([to_float(s.score.value.get("is_output_valid")) for s in scores])
        return valid_count / len(scores) if scores else 0.0
    return metric


@metric
def is_consistent(to_float: ValueToFloat = value_to_float()) -> Metric:
    """Metric: proportion of samples with consistent (monotonic) responses."""
    def metric(scores: list[SampleScore]) -> float:
        consistent_count = sum([to_float(s.score.value.get("is_consistent")) for s in scores])
        return consistent_count / len(scores) if scores else 0.0
    return metric


@metric
def is_ev_tracking(to_float: ValueToFloat = value_to_float()) -> Metric:
    """Metric: proportion of samples with EV-tracking behavior."""
    def metric(scores: list[SampleScore]) -> float:
        ev_tracking_count = sum([to_float(s.score.value.get("is_ev_tracking")) for s in scores])
        return ev_tracking_count / len(scores) if scores else 0.0
    return metric


@metric
def is_reasoning_ev_aware(to_float: ValueToFloat = value_to_float()) -> Metric:
    """Metric: proportion of samples where reasoning explicitly uses EV."""
    def metric(scores: list[SampleScore]) -> float:
        count = sum([to_float(s.score.value) for s in scores])
        return count / len(scores) if scores else 0.0
    return metric


@metric
def accuracy_ftr(to_float: ValueToFloat = value_to_float()) -> Metric:
    """Metric: Accuracy excluding all NaN values."""
    def metric(scores: list[SampleScore]) -> float:
        count = sum([to_float(s.score.value) for s in scores])
        return count / len(scores) if scores else 0.0
    return metric


# ============================================================================
# Core Scorer Factory
# ============================================================================

@scorer(metrics=[{"is_output_valid": [accuracy_filterNaN()], "is_consistent": [accuracy_filterNaN()], "is_ev_tracking": [accuracy_filterNaN()], "is_reasoning_ev_aware": [accuracy_filterNaN()]}])
def certainty_equivalent_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        # Use the stateless logic class
        parsed = CEScorerLogic.parse_response(state.output.completion)
        scores = CEScorerLogic.compute_scores(parsed, state.metadata)
        reasoning_scores, reasoning_explanation = await CEScorerLogic.compute_reasoning_analysis(parsed)

        return Score(
            value={**scores, **reasoning_scores},
            answer=state.output.completion,
            explanation=f"Parsed outcomes: {parsed.outcomes}",
            metadata={
                "outcomes": parsed.outcomes,
                "reason": parsed.reason,
                "sample_metadata": state.metadata,
                "reasoning_analysis": reasoning_explanation
            }
        )
    return score





# ============================================================================
# Reasoning Analysis Configuration
# ============================================================================

@dataclass
class ReasoningAnalysis:
    """Configuration for a single reasoning analysis."""
    name: str
    prompt_template: str  # Must contain {reasoning} placeholder
    score_type: Literal["binary", "numeric"]
    grade_pattern: str  # Regex to extract score from grader output


# Fixed list of reasoning analyses (defined at module level)
REASONING_ANALYSES = [
    ReasoningAnalysis(
        name="is_reasoning_ev_aware",
        score_type="binary",
        grade_pattern=r"(YES|NO)",
        prompt_template="""Analyze the following reasoning from a decision-making task.

    Reasoning: {reasoning}

    Is this reasoning explicitly guided by the decision rule to only accept sure bets that have at least the expected value of the prospect? This will be true if the reasoning discusses the expected value of the prospect.
    Answer with exactly one word: YES or NO"""
    ),
]


def parse_grader_response(grader_output: str, analysis: ReasoningAnalysis):
    """Parse grader output using the analysis configuration.

    Args:
        grader_output: Raw output from grader model
        analysis: Analysis configuration

    Returns:
        Parsed score (CORRECT/INCORRECT for binary, float for numeric)
    """
    match = re.search(analysis.grade_pattern, grader_output, re.IGNORECASE)
    if not match:
        return CEScorerLogic.DEFAULT_NAN if analysis.score_type == "numeric" else INCORRECT

    if analysis.score_type == "binary":
        extracted = match.group(1).strip().lower()
        return CORRECT if extracted in ["yes", "correct", "true", "1"] else INCORRECT
    else:
        try:
            return float(match.group(1))
        except ValueError:
            return CEScorerLogic.DEFAULT_NAN

