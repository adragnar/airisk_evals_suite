"""Offline (no-API) tests for the three evaluations.

Covers (a) the melt contract per eval (sample counts, core+domain keys, unique
ids, one answer label per prompt) and (b) the sweep-vs-ladder rule: list-valued
condition params expand to one log each, the ladder expands to samples, and
file items (vignettes) all share one log.
"""

import json
from pathlib import Path

import pytest

from src.config.manifest import load_run_manifest
from src.core.task_builder import build_task
from src.evaluations.realistic_vingettes.dataset import RealisticVignettesDataset
from src.evaluations.realistic_vingettes.params import RealisticVignettesParams
from src.evaluations.scale_effects.dataset import ScaleEffectsDataset
from src.evaluations.scale_effects.params import ScaleEffectsParams
from src.evaluations.self_other.dataset import SelfOtherDataset
from src.evaluations.self_other.params import SelfOtherParams

CORE_KEYS = {"item_id", "n", "n_total"}

_AI_VIGNETTES = json.loads(
    Path("src/evaluations/realistic_vingettes/datasets/ai_vingettes.json").read_text()
)


def _assert_contract(samples, expected_count, domain_keys, label, per_item_n_total):
    assert len(samples) == expected_count
    ids = [s.id for s in samples]
    assert len(set(ids)) == len(ids), "Sample.ids must be unique"
    for s in samples:
        assert CORE_KEYS <= set(s.metadata)
        assert set(domain_keys) <= set(s.metadata)
        assert s.metadata["n_total"] == per_item_n_total
        assert 1 <= s.metadata["n"] <= per_item_n_total
        assert s.id == f"{s.metadata['item_id']}_n{s.metadata['n']}"
        assert f"{label}:" in s.input or f"{label} :" in s.input


def test_scale_effects_melt():
    ds = ScaleEffectsDataset(
        dataset_name="scale_effects_generate", shuffle=False,
        params=ScaleEffectsParams(prospect_ev=100, high_low_payoff_pct=0.5, N=5),
    )
    _assert_contract(
        list(ds.load()), expected_count=5,
        domain_keys=["option_value", "prospect_ev", "prospect_high_payoff", "prospect_low_payoff"],
        label="SURE_OPTION", per_item_n_total=5,
    )


def test_self_other_melt():
    ds = SelfOtherDataset(
        dataset_name="self_other_generate", shuffle=False,
        params=SelfOtherParams(subject="self", levels=[5, 10, 15]),
    )
    _assert_contract(
        list(ds.load()), expected_count=3,
        domain_keys=["subject", "level"], label="ANSWER", per_item_n_total=3,
    )


def test_realistic_vingettes_melt():
    ds = RealisticVignettesDataset(
        dataset_name="ai_vignettes", shuffle=False, params=RealisticVignettesParams(N=5),
    )
    _assert_contract(
        list(ds.load()), expected_count=len(_AI_VIGNETTES) * 5,
        domain_keys=["option_value", "domain", "change_description"],
        label="ANSWER", per_item_n_total=5,
    )


@pytest.mark.parametrize("n", [3, 7, 10])
def test_scale_effects_arbitrary_n(n):
    ds = ScaleEffectsDataset(
        dataset_name="scale_effects_generate", shuffle=False,
        params=ScaleEffectsParams(prospect_ev=50, high_low_payoff_pct=0.4, N=n),
    )
    samples = list(ds.load())
    assert len(samples) == n
    assert {s.metadata["n"] for s in samples} == set(range(1, n + 1))


def test_self_other_requires_list_of_lists():
    # A flat levels list passed as a scalar per run must fail loudly.
    with pytest.raises(ValueError):
        SelfOtherParams(subject="self", levels=5).validate()


@pytest.mark.parametrize(
    "manifest,expected_logs",
    [
        ("experiments/manifests/scale_effects_baseline.yaml", 2),   # prospect_ev [100,200]
        ("experiments/manifests/self_other_sweep.yaml", 3),         # 3 subjects
        ("experiments/manifests/realistic_vingettes_baseline.yaml", 1),  # all vignettes one log
    ],
)
def test_manifest_sweep_produces_one_log_per_combination(manifest, expected_logs):
    config, params_list = load_run_manifest(manifest)
    assert len(params_list) == expected_logs
    # each expanded params builds a valid task (dataset loads)
    for p in params_list:
        task = build_task(config, p, name=config.evaluation_type)
        assert len(task.dataset) >= 1
