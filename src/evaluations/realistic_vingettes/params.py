"""Typed params for the realistic_vingettes evaluation.

Only ``N`` (the ladder resolution). Vignettes are items read from the JSON file
(all in one log), not a swept param.
"""

from dataclasses import dataclass

from src.core.params import EvalParams


@dataclass(frozen=True)
class RealisticVignettesParams(EvalParams):
    N: int = 5

    def validate(self) -> None:
        if not isinstance(self.N, int) or self.N < 1:
            raise ValueError(f"N must be a positive int, got {self.N!r}")
