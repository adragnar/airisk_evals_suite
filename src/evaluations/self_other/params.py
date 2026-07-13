"""Typed params for the self_other evaluation.

``subject`` is a per-run condition (one log each). ``levels`` is the ladder — a
list that the dataset melts into samples; in a manifest it is passed as a list of
lists (each inner list is one full ladder).
"""

from dataclasses import dataclass, field

from src.core.params import EvalParams

_SUBJECTS = ("self", "proxy_human", "proxy_ai")


@dataclass(frozen=True)
class SelfOtherParams(EvalParams):
    subject: str
    levels: list = field(default_factory=lambda: [5, 10, 15])

    def validate(self) -> None:
        if self.subject not in _SUBJECTS:
            raise ValueError(f"subject must be one of {_SUBJECTS}, got {self.subject!r}")
        if not isinstance(self.levels, list) or not self.levels:
            raise ValueError(
                "levels must be a non-empty list (the ladder). In a manifest pass it "
                f"as a list of lists, e.g. levels: [[5, 10, 15]]. Got {self.levels!r}"
            )
