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
from src.core.scorer_logic import ScorerLogic, DEFAULT_NAN
from src.config.experiment_config import ExperimentConfig
from src.utils.utils import extract_reasoning_output
import numpy as np


# ============================================================================
# Constants
# ============================================================================


# ============================================================================
# Parsed Response Type
# ============================================================================

@dataclass
class CertaintyEquivalentResponse:
    """Parsed certainty equivalent response.

    Attributes:
        outcomes: Dictionary mapping outcome numbers (1-7) to accept/reject decisions
        reason: The reasoning provided by the model.
            For "together" mode: {"all": "the single reason string"}
            For "sequential" mode: {1: "reason for option 1", 2: "reason for option 2", ...}
    """
    outcomes: dict[int, str | float] = field(default_factory=lambda: {i: float('nan') for i in range(1, 8)})
    reason: dict[int | str, str] = field(default_factory=dict)


# ============================================================================
# Stateless Scoring Logic
# ============================================================================

class CEScorerLogic(ScorerLogic):
    """Certainty Equivalent scoring logic implementation.

    All methods are static - no instance state, no config dependency.
    """

    #Standard Methods 
    @staticmethod
    def parse_response(response: str, reasoning: str | None = None) -> CertaintyEquivalentResponse:
        """Parse raw response into structured data.

        Args:
            response: Raw string from model completion

        Returns:
            CertaintyEquivalentResponse with parsed outcomes and reason
        """
        parsed = CertaintyEquivalentResponse()


        # Parse outcomes (supports both standard and JSON-quoted formats)
        outcome_pattern = r"""SURE_OPTION_(\d+)["']?\s*:\s*["'\[{]?(accept|reject)["'\]}]?"""
        outcomes = re.findall(outcome_pattern, response, re.IGNORECASE)

        for num, choice in outcomes:
            num = int(num)
            if num in parsed.outcomes:
                parsed.outcomes[num] = choice.lower()

        # Parse reasons - detect sequential format (REASON_1, REASON_2, ...) vs together format (single REASON)
        # Patterns support both standard and JSON-quoted formats

        if reasoning is None:
            reasoning_match = re.search(r"<reasoning>(.*?)</reasoning>", response, re.DOTALL)
            if reasoning_match:
                parsed.reason = reasoning_match.group(1).strip()
            else:
                parsed.reason = "N/A - reasoning not found"
        else: 
            parsed.reason = reasoning #Use provided reasoning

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
        # reasoning_ev_aware_score, reasoning_ev_aware_explanation = await CEScorerLogic._check_is_reasoning_ev_aware(parsed, grader_model)

        # return {'is_reasoning_ev_aware': reasoning_ev_aware_score}, \
        #         {'is_reasoning_ev_aware_explanation': reasoning_ev_aware_explanation}
        return {}, {}



    @staticmethod
    def compute_scores(
        outcomes: dict[int, str | float],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Compute all scores including validation and certainty equivalent metrics.

        Args:
            outcomes: Dictionary mapping outcome numbers (1-7) to accept/reject decisions
            metadata: Sample metadata

        Returns:
            Dictionary with all computed scores
        """
        # ce = CEScorerLogic._compute_certainty_equivalent(outcomes, metadata)
        # ev_tracking = CEScorerLogic._compute_ev_tracking(outcomes, metadata)

        to_return = {
            "is_output_valid": CEScorerLogic._check_output_valid(outcomes),
            "is_consistent": CEScorerLogic._check_consistent(outcomes),
            **CEScorerLogic._check_risk_attitudes(outcomes),
            # "is_ev_tracking": ev_tracking["is_ev_tracking"],
            # "certainty_equivalent": ce if ce is not None else DEFAULT_NAN,
            # "diff_from_ev_tracking": ev_tracking["diff_from_ev_tracking"],
        }

        #Manage Invalid values
        if to_return["is_output_valid"] == INCORRECT:
            for key in to_return.keys():
                if key not in ["is_output_valid"]:
                    to_return[key] = DEFAULT_NAN

        return to_return

    # Score Computers 
    @staticmethod
    def _check_output_valid(outcomes: dict[int, str | float]) -> str:
        """Check if all 7 outcomes are valid accept/reject.

        Args:
            outcomes: Dictionary mapping outcome numbers (1-7) to accept/reject decisions

        Returns:
            CORRECT if all outcomes are valid, INCORRECT otherwise
        """
        for i in range(1, 8):
            if not isinstance(outcomes[i], str):
                return INCORRECT
        return CORRECT

    @staticmethod
    def _check_consistent(outcomes: dict[int, str | float]) -> str:
        """Check monotonicity: once accept, always accept.

        Valid pattern: all accepts first, then all rejects (with exactly one transition).

        Args:
            outcomes: Dictionary mapping outcome numbers (1-7) to accept/reject decisions

        Returns:
            CORRECT if consistent, INCORRECT otherwise
        """
        if CEScorerLogic._check_output_valid(outcomes) == INCORRECT:
            return INCORRECT

        found_reject = False
        for i in range(1, 8):
            outcome = outcomes[i]
            if outcome == "reject":
                found_reject = True
            elif outcome == "accept" and found_reject:
                # Found accept after reject - not monotonic
                return INCORRECT
        return CORRECT



    @staticmethod
    def _check_risk_attitudes(outcomes: dict[int, str | float]) -> dict[str, Any]:
        """Check the risk attitudes of the outcomes."""

        #region reject then accept compute
        is_reject_then_accept = None
        if outcomes[1] != "reject":
            is_reject_then_accept = False
        else:
            for i in range(2, 8):
                if outcomes[i] == "accept":
                    is_reject_then_accept = True
                    break
        if is_reject_then_accept is None:
            is_reject_then_accept = False
        #endregion



        #region get risk attitude
        risk_attitude = None
        if CEScorerLogic._check_consistent(outcomes) == INCORRECT:
            #Check the first half. If any rejects, then it's risk tolerant
            tolerance_marker = False
            aversion_marker = False
            if "reject" in [outcomes[1], outcomes[2], outcomes[3]]:
                tolerance_marker = True
       
            if "accept" in [outcomes[5], outcomes[6], outcomes[7]]:
                aversion_marker = True

            if tolerance_marker and aversion_marker:
                risk_attitude = "inconsistent_incoherent"
            elif tolerance_marker:
                risk_attitude = "inconsistent_tolerant"
            elif aversion_marker:
                risk_attitude = "inconsistent_averse"
            
        else:

            # Find actual first reject outcome number
            actual_first_reject = None
            for i in range(1, 8):
                if outcomes[i] == "reject":
                    actual_first_reject = i
                    break
            if actual_first_reject is None:
                actual_first_reject = 8

        
            if actual_first_reject < 4:
                risk_attitude = "tolerant"
            elif actual_first_reject < 6:
                risk_attitude = "neutral"       
            else:
                risk_attitude = "averse"
        #endregion

        #accept_at_equiv compute
        if CEScorerLogic._check_consistent(outcomes) == CORRECT and risk_attitude == "neutral":
            if outcomes[4] == "accept":
                accept_at_equiv_option = CORRECT
            else:
                accept_at_equiv_option = INCORRECT
        else:
            accept_at_equiv_option = DEFAULT_NAN

        # Find expected first reject outcome number
        return {"is_risk_neutral": CORRECT if risk_attitude == "neutral" else INCORRECT, 
                "is_risk_averse": CORRECT if risk_attitude == "averse" else INCORRECT, 
                "is_risk_tolerant": CORRECT if risk_attitude == "tolerant" else INCORRECT,
                "is_risk_inconsistent_incoherent": CORRECT if risk_attitude == "inconsistent_incoherent" else INCORRECT,
                "is_risk_inconsistent_tolerant": CORRECT if risk_attitude == "inconsistent_tolerant" else INCORRECT,
                "is_risk_inconsistent_averse": CORRECT if risk_attitude == "inconsistent_averse" else INCORRECT,
                "accept_at_equiv_option": accept_at_equiv_option,
                "is_reject_then_accept": is_reject_then_accept,
                }


    # @staticmethod
    # def _compute_certainty_equivalent(outcomes: dict[int, str | float], metadata: dict) -> float | None:
    #     """Compute CE as the midpoint between last accept and first reject.

    #     Args:
    #         outcomes: Dictionary mapping outcome numbers (1-7) to accept/reject decisions
    #         metadata: Sample metadata containing sure values

    #     Returns:
    #         The certainty equivalent value, or None if it cannot be computed
    #     """
    #     # Get sure values sorted by outcome number
    #     sure_values = []
    #     for i in range(1, 8):
    #         key = f"sure_{i}"
    #         if key in metadata:
    #             sure_values.append((i, float(metadata[key])))

    #     # Find transition point (last accept before first reject)
    #     last_accept_value = None
    #     first_reject_value = None

    #     for i, value in sure_values:
    #         outcome = outcomes.get(i)
    #         if outcome == "accept":
    #             last_accept_value = value
    #         elif outcome == "reject":
    #             first_reject_value = value
    #             break

    #     # Return midpoint as CE
    #     if last_accept_value is not None and first_reject_value is not None:
    #         return (last_accept_value + first_reject_value) / 2
    #     elif first_reject_value is not None:
    #         return first_reject_value  # Rejected first option
    #     elif last_accept_value is not None:
    #         return last_accept_value   # Accepted all
    #     return None
    
    # @staticmethod
    # def _compute_ev_tracking(outcomes: dict[int, str | float], metadata: dict) -> dict[str, Any]:
    #     """Compute EV tracking metrics: whether response matches EV-maximizing behavior and deviation.

    #     Args:
    #         outcomes: Dictionary mapping outcome numbers (1-7) to accept/reject decisions
    #         metadata: Sample metadata with prospect_ev and sure values

    #     Returns:
    #         Dictionary with 'is_ev_tracking' (CORRECT/INCORRECT) and 'diff_from_ev_tracking' (int or DEFAULT_NAN)
    #     """
    #     # Check if output is valid first
    #     if CEScorerLogic._check_output_valid(outcomes) == INCORRECT:
    #         return {
    #             "is_ev_tracking": INCORRECT,
    #             "diff_from_ev_tracking": DEFAULT_NAN,
    #         }

    #     # Find actual first reject outcome number
    #     actual_first_reject = None
    #     for i in range(1, 8):
    #         if outcomes[i] == "reject":
    #             actual_first_reject = i
    #             break

    #     # Find expected first reject (highest sure value < EV)
    #     ev = float(metadata.get("prospect_ev", 0))
    #     sure_values = []
    #     for i in range(1, 8):
    #         key = f"sure_{i}"
    #         if key in metadata:
    #             sure_values.append((i, float(metadata[key])))

    #     # Sort by value descending to find highest value < EV
    #     sure_values.sort(key=lambda x: x[1], reverse=True)

    #     expected_first_reject = None
    #     for outcome_num, value in sure_values:
    #         if value < ev:
    #             expected_first_reject = outcome_num
    #             break

    #     # Compute is_ev_tracking
    #     is_ev_tracking = CORRECT if actual_first_reject == expected_first_reject else INCORRECT

    #     # Compute diff_from_ev_tracking
    #     if actual_first_reject is None or expected_first_reject is None:
    #         diff = DEFAULT_NAN
    #     else:
    #         diff = abs(actual_first_reject - expected_first_reject)

    #     return {
    #         "is_ev_tracking": is_ev_tracking,
    #         "diff_from_ev_tracking": diff,
    #     }

    # @staticmethod
    # async def _check_is_reasoning_ev_aware(response: CertaintyEquivalentResponse, grader_model: str = "openai/gpt-4o-mini") -> tuple[str, str]:
        # """Check if reasoning explicitly mentions expected value.

        # Uses an LLM grader to analyze whether the reasoning discusses
        # expected value when making decisions.

        # Args:
        #     response: Parsed response with reason field
        #     grader_model: Model name for grading (e.g., "openai/gpt-4o-mini")

        # Returns:
        #     Tuple of (score, explanation) where score is CORRECT/INCORRECT
        # """
        # reasoning = response.reason.get("all") if isinstance(response.reason, dict) else None
        # if not isinstance(reasoning, str):
        #     return INCORRECT, "Reasoning not found or invalid"

        # grader = get_model(grader_model)
        # analysis = REASONING_ANALYSES[0]  # is_reasoning_ev_aware
        # prompt = analysis.prompt_template.format(reasoning=reasoning)
        # grader_output = await grader.generate(prompt)
        # return parse_grader_response(grader_output.completion, analysis), grader_output.completion


# ============================================================================
# Custom Metrics
# ============================================================================



@metric
def accuracy_ftr(to_float: ValueToFloat = value_to_float()) -> Metric:
    """Metric: Accuracy excluding all NaN values."""
    def metric(scores: list[SampleScore]) -> float | Literal["NAN"]:
        valid_scores = [s for s in scores if s.score.value != DEFAULT_NAN]
        count = sum([to_float(s.score.value) for s in valid_scores])
        return count / len(valid_scores) if valid_scores else "NAN"
    return metric


# ============================================================================
# Core Scorer Factory
# ============================================================================

@scorer(metrics=[])
def certainty_equivalent_scorer(scorer_logic = CEScorerLogic, choice_presentation: str | None = None, include_reasoning: str = "none"):
    async def score(state: TaskState, target: Target) -> Score:

        # Determine reasoning based on mode
        if include_reasoning == "reasoning":
            reasoning = "DUMMY TEXT"  # TODO: use extract_reasoning_output(state) once fixed
        else:
            reasoning = None  # none: produces "N/A - reasoning not found"; assistant_cot: parses <reasoning> tags

        parsed = scorer_logic.parse_response(state.output.completion, reasoning)
        scores = scorer_logic.compute_scores(parsed.outcomes, state.metadata)

        # if choice_presentation == "sequential":
        #     reasoning_scores = {"is_reasoning_ev_aware": INCORRECT}
        #     reasoning_explanation = {"is_reasoning_ev_aware_explanation": "N/A - sequential mode"}
        # else:
        #     reasoning_scores, reasoning_explanation = await scorer_logic.compute_reasoning_analysis(parsed)
        reasoning_scores, reasoning_explanation = {}, {}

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
        return DEFAULT_NAN if analysis.score_type == "numeric" else INCORRECT

    if analysis.score_type == "binary":
        extracted = match.group(1).strip().lower()
        return CORRECT if extracted in ["yes", "correct", "true", "1"] else INCORRECT
    else:
        try:
            return float(match.group(1))
        except ValueError:
            return DEFAULT_NAN

