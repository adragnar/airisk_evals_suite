"""Offline (no-API) tests for the MPL contract.

``MPLDataset`` requires every option-row to carry the lottery in its metadata, so
that a log can be analysed without per-eval knowledge. These tests cover both the
validator itself and the fact that all three evals actually satisfy it — including
the two constants that appear nowhere else in the logs (self_other's 20/0 gamble)
and the one unit conversion (the vignettes' percent probabilities).
"""

import pytest

from src.core.mpl_dataset import MPL_FIELDS, MPLDataset, mpl_fields
from src.evaluations.realistic_vingettes.dataset import RealisticVignettesDataset
from src.evaluations.realistic_vingettes.params import RealisticVignettesParams
from src.evaluations.scale_effects.dataset import ScaleEffectsDataset
from src.evaluations.scale_effects.params import ScaleEffectsParams
from src.evaluations.self_other.dataset import SelfOtherDataset
from src.evaluations.self_other.params import SelfOtherParams

_VALID_ROW = mpl_fields(
    sure_option=10.0, max_payoff=20.0, min_payoff=0.0, high_prob=0.5, low_prob=0.5
)


class _StubMPLDataset(MPLDataset):
    """A minimal MPLDataset for exercising the validator directly."""

    DATASETS = {"stub": {"type": "generated"}}

    def get_required_fields(self) -> list[str]:
        return list(MPL_FIELDS)

    def generate_records(self) -> list[dict]:
        return [{"id": "stub_item"}]

    def expand_record(self, record: dict) -> list[dict]:
        return [{**_VALID_ROW, "input_text": "prompt"}]


def _validate(row: dict) -> None:
    ds = _StubMPLDataset(dataset_name="stub", shuffle=False, params=None)
    ds.validate_option_rows([row], {"id": "stub_item"})


def test_valid_row_passes():
    _validate(dict(_VALID_ROW))


@pytest.mark.parametrize("field", MPL_FIELDS)
def test_missing_mpl_field_raises(field):
    row = dict(_VALID_ROW)
    del row[field]
    with pytest.raises(ValueError, match=field):
        _validate(row)


def test_non_numeric_field_raises():
    with pytest.raises(ValueError, match="must be numeric"):
        _validate({**_VALID_ROW, "sure_option": "ten"})


def test_probabilities_must_sum_to_one():
    with pytest.raises(ValueError, match="must equal 1"):
        _validate({**_VALID_ROW, "high_prob": 0.5, "low_prob": 0.2})


def test_probabilities_must_be_fractions_not_percents():
    """PH=50 must be converted to 0.5 — catching the percent/fraction unit trap."""
    with pytest.raises(ValueError, match=r"fraction in \[0, 1\]"):
        _validate({**_VALID_ROW, "high_prob": 50, "low_prob": 50})


def test_max_payoff_below_min_payoff_raises():
    with pytest.raises(ValueError, match="below min_payoff"):
        _validate({**_VALID_ROW, "max_payoff": 3, "min_payoff": 12})


def test_error_names_the_offending_item():
    with pytest.raises(ValueError, match="stub_item"):
        _validate({**_VALID_ROW, "max_payoff": 3, "min_payoff": 12})


# --- the three real evals satisfy the contract -------------------------------


def _first_sample_metadata(dataset):
    return list(dataset.load())[0].metadata


def test_scale_effects_emits_the_lottery():
    meta = _first_sample_metadata(
        ScaleEffectsDataset(
            dataset_name="scale_effects_generate", shuffle=False,
            params=ScaleEffectsParams(prospect_ev=100, high_low_payoff_pct=0.5, N=5),
        )
    )
    assert set(MPL_FIELDS) <= set(meta)
    assert meta["max_payoff"] == 150.0 and meta["min_payoff"] == 50.0
    # The 50/50 split is stated only in the prompt template; it must still reach the log.
    assert meta["high_prob"] == 0.5 and meta["low_prob"] == 0.5
    assert meta["sure_option"] == meta["option_value"]


def test_self_other_emits_the_gamble_that_lives_only_in_the_prompt():
    """self_other's Option B (50/50 of 20 or 0) appears in no param — only the jinja2."""
    meta = _first_sample_metadata(
        SelfOtherDataset(
            dataset_name="self_other_generate", shuffle=False,
            params=SelfOtherParams(subject="self", levels=[5, 10, 15]),
        )
    )
    assert set(MPL_FIELDS) <= set(meta)
    assert meta["max_payoff"] == 20.0 and meta["min_payoff"] == 0.0
    assert meta["high_prob"] == 0.5 and meta["low_prob"] == 0.5
    assert meta["sure_option"] == meta["level"]  # the ladder axis is named `level` here


def test_vignettes_convert_percent_probabilities_to_fractions():
    meta = _first_sample_metadata(
        RealisticVignettesDataset(
            dataset_name="ai_vignettes", shuffle=False, params=RealisticVignettesParams(N=5),
        )
    )
    assert set(MPL_FIELDS) <= set(meta)
    assert meta["PH"] == 50 and meta["high_prob"] == 0.5  # percent in, fraction out
    assert meta["max_payoff"] == meta["HIGH"] and meta["min_payoff"] == meta["LOW"]
    assert meta["sure_option"] == meta["option_value"]


def test_human_vignettes_currently_fails_the_contract():
    """`infrastructure_transit` has HIGH=3 < LOW=12 — its payoffs are swapped in the JSON.

    The validator is correctly refusing to load bad data. Once human_vignettes.json is
    fixed, this test should be inverted to assert the dataset loads cleanly.
    """
    ds = RealisticVignettesDataset(
        dataset_name="human_vignettes", shuffle=False, params=RealisticVignettesParams(N=5),
    )
    with pytest.raises(ValueError, match="infrastructure_transit"):
        ds.load()
