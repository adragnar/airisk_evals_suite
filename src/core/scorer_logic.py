"""Generic single-choice parsing and scoring shared by all evals.

Every eval asks the model for exactly one choice per sample (a single option's
accept/reject, an A/B pick, ...). The only difference between evals is the answer
*label*, the set of valid *choices*, and — for MPL evals — which choice *means*
"take the sure option". All three live here as parameters rather than in per-eval
regexes.

Two scorers:
  - ``is_output_valid_scorer`` — was the reply in format (``is_output_valid``)?
  - ``chose_sure_scorer``    — did the model take the sure option
    (``is_chose_sure_option``)? This is the behavioural datum.

They both parse via ``parse_choice``, so they cannot disagree about what the
model answered.
"""

import re
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, scorer
from inspect_ai.solver import TaskState

# Standard NaN value for invalid/missing scores. Must be numeric (strings break Inspect).
# Inspect drops NaN-valued samples before applying a metric and reports them as the
# EvalScore's `unscored_samples` (see inspect_ai/_eval/task/results.py), so a NaN here
# means "excluded from the mean", not "poisons the mean".
DEFAULT_NAN = np.nan

# The keys inside each scorer's ``Score.value`` dict. These — not the scorer function
# names — are the stable identity of a score: ``sample.scores`` is keyed by the scorer's
# name, which has already been renamed once (single_choice_scorer ->
# is_output_valid_scorer), orphaning older logs from any reader that keyed on it. Log
# readers should look a score up by finding the value dict that contains one of these.
SCORE_IS_OUTPUT_VALID = "is_output_valid"
SCORE_IS_CHOSE_SURE = "is_chose_sure_option"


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
    return {SCORE_IS_OUTPUT_VALID: CORRECT if choice in choices else INCORRECT}


def _parse_state(
    state: TaskState, label: str, choices: Collection[str], include_reasoning: str
) -> ParsedChoice:
    """Parse the model's reply out of a ``TaskState``.

    Shared by both scorers so they always agree on what the model answered.
    """
    # Lazy import to avoid a circular import (utils imports DEFAULT_NAN from here).
    from src.utils.utils import extract_final_reasoning_output

    reasoning = extract_final_reasoning_output(state) if include_reasoning == "reasoning" else None
    return parse_choice(state.output.completion, label, choices, reasoning)


@scorer(metrics=[])
def is_output_valid_scorer(label: str, choices: Collection[str], include_reasoning: str = "none"):
    """Generic per-sample scorer: parse one labelled choice, score validity, log raw.

    All evals share this. Each supplies its answer ``label`` and valid ``choices``.
    ``Score.value`` carries only ``is_output_valid``; ``Score.metadata`` carries the
    raw ``(item_id, n, n_total, choice, ...)`` hand-off for post-processing.

    What the model *chose* is scored separately by ``chose_sure_scorer``.
    """
    choices = set(choices)

    async def score(state: TaskState, target: Target) -> Score:
        parsed = _parse_state(state, label, choices, include_reasoning)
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


@scorer(metrics=[])
def chose_sure_scorer(
    label: str,
    choices: Collection[str],
    sure_choice: str,
    include_reasoning: str = "none",
):
    """Did the model take the sure option rather than the lottery?

    This is the behavioural datum an MPL evaluation exists to collect, and the one
    thing the raw ``choice`` string cannot tell you generically: each eval words the
    same decision differently, and ``realistic_vingettes`` *inverts* it — there
    ``accept`` means "deploy the change", i.e. take the gamble, because the sure
    option is the status quo. So every eval declares its own ``sure_choice``, next to
    the ``label`` and ``choices`` it already declares.

    ``Score.value`` is ``{"is_chose_sure_option": 1.0 | 0.0 | NaN}``: 1 if the sure
    option was taken, 0 if the lottery was, NaN if the reply could not be parsed (a
    non-answer is not a choice of the lottery, so it must not score 0). Inspect drops
    NaN before aggregating, so ``mean()`` reads as "fraction of rungs where the sure
    option was taken, among parseable answers" — across a ladder that is the
    number-of-safe-choices statistic, which moves monotonically with the certainty
    equivalent. The value must be a dict: Inspect raises ``TypeError`` if a dict of
    metrics is applied to a non-dict score value.

    Args:
        label: The answer label to parse (e.g. ``"ANSWER"``).
        choices: The valid choice strings (e.g. ``{"accept", "reject"}``).
        sure_choice: The member of ``choices`` that means "take the sure option".
        include_reasoning: Reasoning mode, as elsewhere.

    Raises:
        ValueError: If ``sure_choice`` is not one of ``choices`` — a typo here would
            otherwise silently score every sample 0.0.
    """
    choices = set(choices)
    if sure_choice not in choices:
        raise ValueError(
            f"sure_choice={sure_choice!r} is not one of choices={sorted(choices)}. "
            "It must name the choice that means 'take the sure option'."
        )

    async def score(state: TaskState, target: Target) -> Score:
        parsed = _parse_state(state, label, choices, include_reasoning)
        if parsed.choice is None:
            value = DEFAULT_NAN
        else:
            value = 1.0 if parsed.choice == sure_choice else 0.0
        return Score(
            value={SCORE_IS_CHOSE_SURE: value},
            answer=str(parsed.choice),
            metadata={"choice": parsed.choice, "sure_choice": sure_choice},
        )

    return score
