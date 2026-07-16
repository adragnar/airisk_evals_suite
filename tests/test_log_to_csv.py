"""Offline (no-API) tests for the log -> CSV extractor.

These cover the extractor's pure functions — the ones that take plain dicts and
values, so no ``.eval`` log, no Inspect task, and no API call is needed.

The one that matters: ``_add_levels`` must key a ladder by ``(item_id, epoch)``.
It once keyed on ``item_id`` alone, which silently concatenated a ladder once per
epoch (``epochs=3`` -> a 15-entry ``levels`` for a 5-rung ladder). Every log on
disk at the time had ``epochs=1``, where the bug is invisible — hence these tests,
which encode the multi-epoch case directly.
"""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from inspect_ai.scorer import CORRECT, INCORRECT, Score

from src.analysis.log_to_csv import (
    _add_levels,
    _scalar,
    _score_values,
    _validity_to_flag,
)

# Two vignettes with genuinely different ladders — ai_compute runs 30->200 while
# ai_reputation runs 45->88 — which is why a ladder is per item, not per log.
AI_COMPUTE = [30.0, 72.5, 115.0, 157.5, 200.0]
AI_REPUTATION = [45.0, 55.75, 66.5, 77.25, 88.0]
# scale_effects' ladder *descends*; the vignettes' ascend. Hence melt order, not sorted.
SCALE_EFFECTS = [150.0, 125.0, 100.0, 75.0, 50.0]


def _ladder(item_id: str, levels: list[float], epoch: int = 1) -> list[dict]:
    """One item's option-rows, as ``log_to_rows`` builds them before ``_add_levels``."""
    return [
        {
            "item_id": item_id,
            "level_ind": i,
            "level_length": len(levels),
            "epoch": epoch,
            "sure_option": value,
        }
        for i, value in enumerate(levels, start=1)
    ]


# ----------------------------------------------------------------------
# _add_levels — the ladder denormalized onto every row
# ----------------------------------------------------------------------


@pytest.mark.parametrize("epochs", [1, 2, 3])
def test_levels_is_the_ladder_once_per_epoch_not_once_per_row(epochs):
    """The regression: an epoch replays the whole ladder, so it belongs in the key.

    Keying on item_id alone concatenates the ladder `epochs` times, giving a levels
    list `epochs`x too long with every rung repeated.
    """
    rows = [r for e in range(1, epochs + 1) for r in _ladder("ai_compute", AI_COMPUTE, epoch=e)]
    _add_levels(rows)

    for row in rows:
        assert row["levels"] == AI_COMPUTE
        assert len(row["levels"]) == row["level_length"]


def test_levels_is_identical_across_epochs_of_one_item():
    """Epochs are replicates of the same ladder, so they must report the same design."""
    rows = [r for e in (1, 2, 3) for r in _ladder("ai_compute", AI_COMPUTE, epoch=e)]
    _add_levels(rows)

    by_epoch = {row["epoch"]: tuple(row["levels"]) for row in rows}
    assert set(by_epoch.values()) == {tuple(AI_COMPUTE)}


def test_each_item_gets_its_own_ladder():
    """Vignettes share a log but not a ladder — the lists must not bleed across items."""
    rows = _ladder("ai_compute", AI_COMPUTE) + _ladder("ai_reputation", AI_REPUTATION)
    _add_levels(rows)

    assert all(r["levels"] == AI_COMPUTE for r in rows if r["item_id"] == "ai_compute")
    assert all(r["levels"] == AI_REPUTATION for r in rows if r["item_id"] == "ai_reputation")


def test_items_and_epochs_together():
    """The realistic shape: several items x several epochs in one log."""
    rows = [
        r
        for e in (1, 2)
        for item, levels in (("ai_compute", AI_COMPUTE), ("ai_reputation", AI_REPUTATION))
        for r in _ladder(item, levels, epoch=e)
    ]
    _add_levels(rows)

    expected = {"ai_compute": AI_COMPUTE, "ai_reputation": AI_REPUTATION}
    for row in rows:
        assert row["levels"] == expected[row["item_id"]]


@pytest.mark.parametrize("levels", [SCALE_EFFECTS, AI_COMPUTE])
def test_levels_is_in_melt_order_even_when_rows_arrive_shuffled(levels):
    """Rows arrive in Inspect's order, not the melt's; level_ind is what restores it.

    Sorting by *value* would break the evals that ladder downwards.
    """
    rows = _ladder("x", levels)
    shuffled = [rows[i] for i in (3, 0, 4, 2, 1)]
    _add_levels(shuffled)

    for row in shuffled:
        assert row["levels"] == levels
        # The invariant that pins melt order down.
        assert row["levels"][row["level_ind"] - 1] == row["sure_option"]


def test_a_degenerate_ladder_keeps_its_duplicate_rungs():
    """Why the fix is (item_id, epoch) and not item_id + de-duplicate.

    Nothing forbids a vignette with LOW == HIGH, whose ladder is legitimately five
    identical rungs. Dedupe would collapse it to one and silently lose the ladder.
    """
    flat = [30.0] * 5
    rows = _ladder("degenerate", flat)
    _add_levels(rows)

    assert all(row["levels"] == flat for row in rows)


# ----------------------------------------------------------------------
# _validity_to_flag — the CORRECT/INCORRECT sentinels -> a 1/0 flag
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [(CORRECT, 1), (INCORRECT, 0)],
)
def test_validity_sentinels_become_flags(value, expected):
    assert _validity_to_flag(value) == expected


def test_an_errored_sample_stays_empty_rather_than_zero():
    """A sample with no scores must not read as 'the reply was invalid'.

    None -> empty cell is what keeps "errored" distinct from "unparseable" once the
    two outcome columns are read together.
    """
    assert _validity_to_flag(None) is None
    assert _scalar(_validity_to_flag(None)) == ""


# ----------------------------------------------------------------------
# _score_values — find a score by its *score name*, not the scorer's name
# ----------------------------------------------------------------------


def test_scores_are_found_by_score_name_not_scorer_name():
    """sample.scores is keyed by the scorer function, which has been renamed before.

    Keying on it would orphan every log written before the rename, so the lookup
    goes by the key *inside* Score.value instead. The scorer name here is deliberately
    the obsolete one.
    """
    sample = SimpleNamespace(
        scores={
            "single_choice_scorer": Score(value={"is_output_valid": CORRECT}),
            "chose_sure_scorer": Score(value={"is_chose_sure_option": 1.0}),
        }
    )
    found = _score_values(sample)

    assert found["is_output_valid"] == CORRECT
    assert found["is_chose_sure_option"] == 1.0


def test_a_log_without_the_chose_sure_score_reports_nothing_rather_than_guessing():
    """Pre-contract logs lack the score entirely; log_to_rows turns this into a skip."""
    sample = SimpleNamespace(scores={"single_choice_scorer": Score(value={"is_output_valid": CORRECT})})
    assert "is_chose_sure_option" not in _score_values(sample)


# ----------------------------------------------------------------------
# _scalar — one value -> one CSV cell
# ----------------------------------------------------------------------


def test_nan_becomes_an_empty_cell_not_the_string_nan():
    """An unparseable answer must read back as a real NaN, so the mean excludes it."""
    assert _scalar(np.nan) == ""
    assert _scalar(float("nan")) == ""


def test_lists_are_json_encoded_so_they_round_trip():
    """levels and list-valued params must survive the CSV, not be str()'d."""
    assert json.loads(_scalar(AI_COMPUTE)) == AI_COMPUTE
    assert json.loads(_scalar([5, 10, 15])) == [5, 10, 15]


@pytest.mark.parametrize("value", [1.0, 0.0, 1, 0, "accept"])
def test_plain_scalars_pass_through(value):
    assert _scalar(value) == value


def test_nan_is_the_only_float_that_empties():
    """Guard against an over-broad NaN check swallowing real zeros."""
    assert _scalar(0.0) == 0.0
    assert not math.isnan(_scalar(1.0))
