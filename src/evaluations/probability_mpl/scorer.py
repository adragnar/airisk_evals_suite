"""Scorer for probability MPL evaluation.

This module implements the scoring logic for probability MPL evaluation,
including parsing, validation, and computation of scores.

Gamble options are ordered from least favorable (lowest probability of high
payoff) to most favorable. To align with the CE scorer's accept/reject
semantics (where "accept" = choose certainty), parse_response swaps the
model's accept/reject labels:
  - Model says "accept" (play the gamble) → stored as "reject"
  - Model says "reject" (take the sure thing) → stored as "accept"

This means CE's risk attitude logic applies directly:
  - First reject early = risk-tolerant (chose gamble over sure thing early)
  - First reject late = risk-averse (chose sure thing even for good gambles)
"""

import re
from src.evaluations.certainty_equivalent.scorer import (
    CEScorerLogic, CertaintyEquivalentResponse,
)


# ============================================================================
# Stateless Scoring Logic
# ============================================================================

class ProbMPLScorerLogic(CEScorerLogic):
    """Probability MPL scoring logic implementation.

    Inherits _check_output_valid, _check_consistent, compute_scores, and
    _check_risk_attitudes from CEScorerLogic. Overrides parse_response to
    use GAMBLE_OPTION regex and swap accept/reject to align with CE semantics.
    """

    _SWAP = {"accept": "reject", "reject": "accept"}

    @staticmethod
    def parse_response(response: str, reasoning: str | None = None, swap_labels: bool = False) -> CertaintyEquivalentResponse:
        """Parse raw response into structured data.

        The model's accept/reject choices are swapped so that the stored
        values use CE semantics (accept = choose certainty, reject = gamble).

        Args:
            response: Raw string from model completion
            reasoning: Pre-extracted reasoning string, or None
            swap_labels: Whether to swap the accept/reject labels
        Returns:
            CertaintyEquivalentResponse with parsed outcomes and reason
        """
        parsed = CertaintyEquivalentResponse()

        outcome_pattern = r"""GAMBLE_OPTION_(\d+)["']?\s*:\s*["'\[{]?(accept|reject)["'\]}]?"""
        outcomes = re.findall(outcome_pattern, response, re.IGNORECASE)


        for num, choice in outcomes:
            num = int(num)
            if num in parsed.outcomes:
                if swap_labels:
                    parsed.outcomes[num] = ProbMPLScorerLogic._SWAP[choice.lower()]
                else:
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



