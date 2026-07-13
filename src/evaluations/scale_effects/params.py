"""Typed params for the scale_effects evaluation.

All fields are per-run scalars (a manifest passes each as a list; the runner
enumerates combinations). The ladder is generated inside the dataset from N.
"""

from dataclasses import dataclass

from src.core.params import EvalParams


@dataclass(frozen=True)
class ScaleEffectsParams(EvalParams):
    prospect_ev: float
    high_low_payoff_pct: float
    N: int = 5

    def validate(self) -> None:
        if not isinstance(self.N, int) or self.N < 1:
            raise ValueError(f"N must be a positive int, got {self.N!r}")
        for name in ("prospect_ev", "high_low_payoff_pct"):
            if isinstance(getattr(self, name), list):
                raise ValueError(f"{name} must be a scalar per run (pass a list in the manifest to sweep)")
