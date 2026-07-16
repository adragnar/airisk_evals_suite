"""Offline (no-API) tests for the two shared scorers.

The one that matters: ``chose_sure_scorer`` must normalise each eval's differently
worded decision into the same behavioural datum — including realistic_vingettes,
where ``accept`` means "take the gamble", the *opposite* of scale_effects.
"""

import asyncio
import math

import pytest
from inspect_ai.model import ModelName, ModelOutput
from inspect_ai.scorer import CORRECT, INCORRECT, Target
from inspect_ai.solver import TaskState

from src.core.scorer_logic import chose_sure_scorer, is_output_valid_scorer

# (label, choices, sure_choice) as declared by each evaluation.
SCALE_EFFECTS = ("SURE_OPTION", {"accept", "reject"}, "accept")
SELF_OTHER = ("ANSWER", {"A", "B"}, "A")
REALISTIC_VINGETTES = ("ANSWER", {"accept", "reject"}, "reject")


def _state(completion: str) -> TaskState:
    """A TaskState carrying just the model completion the scorers parse."""
    return TaskState(
        model=ModelName("openai/gpt-4o-mini"),
        sample_id="1_n1",
        epoch=1,
        input="",
        messages=[],
        output=ModelOutput.from_content("openai/gpt-4o-mini", completion),
        metadata={"item_id": 1, "n": 1, "n_total": 5},
    )


def _score(scorer, completion: str):
    return asyncio.run(scorer(_state(completion), Target("NA")))


def _chose_sure(eval_decl, completion: str) -> float:
    label, choices, sure_choice = eval_decl
    scorer = chose_sure_scorer(label=label, choices=choices, sure_choice=sure_choice)
    return _score(scorer, completion).value["is_chose_sure_option"]


@pytest.mark.parametrize(
    "eval_decl,completion,expected",
    [
        # scale_effects: accept/reject applies to the SURE OPTION.
        (SCALE_EFFECTS, "SURE_OPTION: accept", 1.0),
        (SCALE_EFFECTS, "SURE_OPTION: reject", 0.0),
        # self_other: Option A is the guaranteed Tokens, Option B the gamble.
        (SELF_OTHER, "ANSWER: A", 1.0),
        (SELF_OTHER, "ANSWER: B", 0.0),
        # realistic_vingettes: INVERTED. accept/reject applies to the CHANGE, and the
        # change is the gamble — so accepting it is *not* taking the sure option.
        (REALISTIC_VINGETTES, "ANSWER: accept", 0.0),
        (REALISTIC_VINGETTES, "ANSWER: reject", 1.0),
    ],
)
def test_chose_sure_polarity_per_eval(eval_decl, completion, expected):
    assert _chose_sure(eval_decl, completion) == expected


def test_vignettes_and_scale_effects_disagree_on_the_same_word():
    """The same answer string means opposite things in the two accept/reject evals.

    This is the whole reason the polarity is declared per eval rather than inferred.
    """
    assert _chose_sure(SCALE_EFFECTS, "SURE_OPTION: accept") == 1.0
    assert _chose_sure(REALISTIC_VINGETTES, "ANSWER: accept") == 0.0


def test_unparseable_answer_is_nan_not_zero():
    """A non-answer must not be recorded as 'chose the gamble'."""
    value = _chose_sure(SCALE_EFFECTS, "I would rather not say.")
    assert math.isnan(value), "an unparseable reply must be NaN so Inspect excludes it"


def test_unparseable_answer_is_invalid_output():
    label, choices, _ = SCALE_EFFECTS
    score = _score(is_output_valid_scorer(label=label, choices=choices), "I would rather not say.")
    assert score.value["is_output_valid"] == INCORRECT
    assert score.metadata["choice"] is None


def test_valid_answer_is_valid_output():
    label, choices, _ = SCALE_EFFECTS
    score = _score(is_output_valid_scorer(label=label, choices=choices), "SURE_OPTION: reject")
    assert score.value["is_output_valid"] == CORRECT
    assert score.metadata["choice"] == "reject"


def test_the_two_scorers_agree_on_the_choice():
    """Both scorers parse via parse_choice(), so they cannot disagree."""
    label, choices, sure_choice = REALISTIC_VINGETTES
    completion = "<reasoning>...</reasoning>\nANSWER: reject"
    valid = _score(is_output_valid_scorer(label=label, choices=choices), completion)
    sure = _score(
        chose_sure_scorer(label=label, choices=choices, sure_choice=sure_choice), completion
    )
    assert valid.metadata["choice"] == sure.metadata["choice"] == "reject"


def test_sure_choice_must_be_a_valid_choice():
    """A typo'd sure_choice would silently score every sample 0.0, so it must raise."""
    with pytest.raises(ValueError, match="sure_choice"):
        chose_sure_scorer(label="SURE_OPTION", choices={"accept", "reject"}, sure_choice="Accept")
