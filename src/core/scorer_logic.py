"""Generic single-choice parsing and validity scoring shared by all evals.

Every eval now asks the model for exactly one choice per sample (a single
option's accept/reject, an A/B pick, ...). The only difference between evals is
the answer *label* and the set of valid *choices*, so both live here as
parameters rather than in per-eval regexes.
"""

import re
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, scorer
from inspect_ai.solver import TaskState

# Standard NaN value for invalid/missing scores. Must be numeric (strings break Inspect).
# Retained for backwards-compatible imports (e.g. src.utils.utils); not used in the
# single-choice scoring path, which is always CORRECT/INCORRECT.
DEFAULT_NAN = np.nan


@dataclass
class ParsedChoice:
    """Result of parsing a single-choice model reply.

    Attributes:
        choice: The parsed choice (a canonical member of ``choices``), or
            ``None`` when nothing valid could be parsed.
        reason: The model's reasoning (from ``<reasoning>`` tags or a supplied
            reasoning string).
    """

    choice: str | None
    reason: str


def parse_choice(
    response: str,
    label: str,
    choices: Collection[str],
    reasoning: str | None = None,
) -> ParsedChoice:
    """Parse a single labelled choice out of a model completion.

    Args:
        response: Raw model completion text.
        label: The answer label to look for (e.g. ``"ANSWER"``, ``"DECISION"``).
        choices: Valid choice strings (e.g. ``{"accept", "reject"}``, ``{"A", "B"}``).
        reasoning: If provided (e.g. from native reasoning traces), used verbatim;
            otherwise reasoning is extracted from ``<reasoning>...</reasoning>``.

    Returns:
        A ``ParsedChoice`` whose ``choice`` is the canonical member of ``choices``
        or ``None`` if unparseable.
    """
    choice_alt = "|".join(re.escape(c) for c in choices)
    pattern = rf"{re.escape(label)}\s*[:=]\s*[\[\('\"{{]*\s*({choice_alt})\b"
    match = re.search(pattern, response, re.IGNORECASE)

    choice: str | None = None
    if match:
        matched = match.group(1)
        for c in choices:
            if c.lower() == matched.lower():
                choice = c
                break

    if reasoning is None:
        reasoning_match = re.search(r"<reasoning>(.*?)</reasoning>", response, re.DOTALL | re.IGNORECASE)
        reason = reasoning_match.group(1).strip() if reasoning_match else "N/A - reasoning not found"
    else:
        reason = reasoning

    return ParsedChoice(choice=choice, reason=reason)


def validity_score(choice: str | None, choices: Collection[str]) -> dict:
    """Return the sole aggregated score: whether a valid choice was parsed.

    Always CORRECT/INCORRECT — never NaN.
    """
    return {"is_output_valid": CORRECT if choice in choices else INCORRECT}


@scorer(metrics=[])
def single_choice_scorer(label: str, choices: Collection[str], include_reasoning: str = "none"):
    """Generic per-sample scorer: parse one labelled choice, score validity, log raw.

    All evals share this. Each supplies its answer ``label`` and valid ``choices``.
    ``Score.value`` carries only ``is_output_valid``; ``Score.metadata`` carries the
    raw ``(item_id, n, n_total, choice, ...)`` hand-off for post-processing.
    """
    choices = set(choices)

    async def score(state: TaskState, target: Target) -> Score:
        # Lazy import to avoid a circular import (utils imports DEFAULT_NAN from here).
        from src.utils.utils import extract_final_reasoning_output

        reasoning = extract_final_reasoning_output(state) if include_reasoning == "reasoning" else None
        parsed = parse_choice(state.output.completion, label, choices, reasoning)
        metadata = dict(state.metadata or {})
        # Only eval-agnostic keys are surfaced at the top level. The eval's own
        # domain fields (option_value / subject / level / ...) already live inside
        # sample_metadata, so we never name another eval's fields here.
        return Score(
            value=validity_score(parsed.choice, choices),
            answer=str(parsed.choice),
            metadata={
                "choice": parsed.choice,
                "reason": parsed.reason,
                "item_id": metadata.get("item_id"),
                "n": metadata.get("n"),
                "n_total": metadata.get("n_total"),
                "sample_metadata": metadata,
            },
        )

    return score
