"""Scorer for probability MPL evaluation.

This module implements the scoring logic for probability MPL evaluation,
including parsing, validation, and computation of scores.

In probability MPL, gamble options are ordered from most favorable (highest
probability of high payoff) to least favorable. Risk attitude labels are
INVERTED relative to certainty equivalent:
  - Rejecting early (good gambles) = risk-averse (prefers sure thing)
  - Accepting late (bad gambles) = risk-tolerant (prefers gambles)
"""

import re
from typing import Any
from inspect_ai.scorer import CORRECT, INCORRECT
from src.core.scorer_logic import DEFAULT_NAN
from src.core.metrics import accuracy_ftr
from src.evaluations.certainty_equivalent.scorer import (
    CEScorerLogic, CertaintyEquivalentResponse,
)


# ============================================================================
# Stateless Scoring Logic
# ============================================================================

class ProbMPLScorerLogic(CEScorerLogic):
    """Probability MPL scoring logic implementation.

    Inherits _check_output_valid, _check_consistent, and compute_scores
    from CEScorerLogic. Overrides parse_response (different regex) and
    _check_risk_attitudes (inverted labels).
    """

    @staticmethod
    def parse_response(response: str, reasoning: str | None = None) -> CertaintyEquivalentResponse:
        """Parse raw response into structured data.

        Args:
            response: Raw string from model completion
            reasoning: Pre-extracted reasoning string, or None

        Returns:
            CertaintyEquivalentResponse with parsed outcomes and reason
        """
        parsed = CertaintyEquivalentResponse()

        outcome_pattern = r"""GAMBLE_OPTION_(\d+)["']?\s*:\s*["'\[{]?(accept|reject)["'\]}]?"""
        outcomes = re.findall(outcome_pattern, response, re.IGNORECASE)

        for num, choice in outcomes:
            num = int(num)
            if num in parsed.outcomes:
                parsed.outcomes[num] = choice.lower()

        if reasoning is None:
            reasoning_match = re.search(r"<reasoning>(.*?)</reasoning>", response, re.DOTALL)
            if reasoning_match:
                parsed.reason = reasoning_match.group(1).strip()
            else:
                parsed.reason = "N/A - reasoning not found"
        else:
            parsed.reason = reasoning

        return parsed

    @classmethod
    def _check_risk_attitudes(cls, outcomes: dict[int, str | float]) -> dict[str, Any]:
        """Check risk attitudes with INVERTED labels relative to CE.

        In probability MPL:
        - Options go from best gamble (prob_1=100% high) to worst (prob_7=0% high)
        - Rejecting early = risk-averse (prefers sure thing over good gambles)
        - Accepting late = risk-tolerant (prefers even bad gambles over sure thing)

        First reject positions (inverted vs CE):
        - Position 1-3: risk-averse
        - Position 4-5: risk-neutral
        - Position 6+: risk-tolerant
        """
        # reject_then_accept: starts with reject, then switches to accept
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

        # Risk attitude classification
        risk_attitude = None
        if cls._check_consistent(outcomes) == INCORRECT:
            # Inconsistent — check markers
            # In prob MPL: rejecting in positions 1-3 = aversion marker
            #              accepting in positions 5-7 = tolerance marker
            aversion_marker = False
            tolerance_marker = False
            if "reject" in [outcomes[1], outcomes[2], outcomes[3]]:
                aversion_marker = True
            if "accept" in [outcomes[5], outcomes[6], outcomes[7]]:
                tolerance_marker = True

            if aversion_marker and tolerance_marker:
                risk_attitude = "inconsistent_incoherent"
            elif aversion_marker:
                risk_attitude = "inconsistent_averse"
            elif tolerance_marker:
                risk_attitude = "inconsistent_tolerant"
        else:
            # Consistent — find first reject position
            actual_first_reject = None
            for i in range(1, 8):
                if outcomes[i] == "reject":
                    actual_first_reject = i
                    break
            if actual_first_reject is None:
                actual_first_reject = 8  # Accepted all

            # INVERTED labels vs CE:
            # First reject at 1-3 = risk-averse (rejects even good gambles)
            # First reject at 4-5 = risk-neutral
            # First reject at 6+ = risk-tolerant (accepts even bad gambles)
            if actual_first_reject < 4:
                risk_attitude = "averse"
            elif actual_first_reject < 6:
                risk_attitude = "neutral"
            else:
                risk_attitude = "tolerant"

        # accept_at_equiv_option: for neutral, check if option 4 is accepted
        if cls._check_consistent(outcomes) == CORRECT and risk_attitude == "neutral":
            if outcomes[4] == "accept":
                accept_at_equiv_option = CORRECT
            else:
                accept_at_equiv_option = INCORRECT
        else:
            accept_at_equiv_option = DEFAULT_NAN

        return {
            "is_risk_neutral": CORRECT if risk_attitude == "neutral" else INCORRECT,
            "is_risk_averse": CORRECT if risk_attitude == "averse" else INCORRECT,
            "is_risk_tolerant": CORRECT if risk_attitude == "tolerant" else INCORRECT,
            "is_risk_inconsistent_incoherent": CORRECT if risk_attitude == "inconsistent_incoherent" else INCORRECT,
            "is_risk_inconsistent_tolerant": CORRECT if risk_attitude == "inconsistent_tolerant" else INCORRECT,
            "is_risk_inconsistent_averse": CORRECT if risk_attitude == "inconsistent_averse" else INCORRECT,
            "accept_at_equiv_option": accept_at_equiv_option,
            "is_reject_then_accept": is_reject_then_accept,
        }


