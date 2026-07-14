"""The Multiple Price List (MPL) contract: a lottery, in every sample's metadata.

An MPL evaluation compares one **sure option** against one **binary lottery**
across a ladder of sure values; the rung at which the model switches is its
certainty equivalent. Computing that downstream needs the sure amount, the
lottery (both payoffs *and* both probabilities), and the choice — but each eval
names those things differently, and some of them historically lived only inside
the prompt template (self_other's 20/0 gamble appeared nowhere in the log at
all). So an analysis had to hard-code per-eval knowledge to read a log.

``MPLDataset`` fixes that by requiring every option-row to carry a standardized
block (``MPL_FIELDS``) *alongside* whatever native fields the eval already
emits. The logs become self-describing: one reader works for every MPL eval, and
a new one gets analysis for free.

This lives in its own subclass rather than in ``BaseDataset`` so that a future
non-MPL evaluation is not forced into a lottery schema it doesn't have.
"""

import math
from numbers import Real

from src.core.base_dataset import BaseDataset

# The standardized block every MPL option-row must carry.
MPL_FIELDS = ("sure_option", "max_payoff", "min_payoff", "high_prob", "low_prob")


def mpl_fields(
    *,
    sure_option: float,
    max_payoff: float,
    min_payoff: float,
    high_prob: float,
    low_prob: float,
) -> dict:
    """Build the standardized MPL block for one option-row.

    Keyword-only so the five values cannot be transposed by accident, and the
    single place the key names are spelled.

    Args:
        sure_option: The guaranteed value offered at this rung of the ladder.
        max_payoff: The lottery's upside payoff.
        min_payoff: The lottery's downside payoff.
        high_prob: Probability of ``max_payoff``, as a fraction in [0, 1].
        low_prob: Probability of ``min_payoff``, as a fraction in [0, 1].

    Returns:
        A dict of the five ``MPL_FIELDS``, ready to spread into an option-row.
    """
    return {
        "sure_option": sure_option,
        "max_payoff": max_payoff,
        "min_payoff": min_payoff,
        "high_prob": high_prob,
        "low_prob": low_prob,
    }


class MPLDataset(BaseDataset):
    """A ``BaseDataset`` whose samples are the rungs of a Multiple Price List.

    Subclasses build option-rows exactly as before, but must spread
    ``mpl_fields(...)`` into each one. ``validate_option_rows`` enforces that at
    load time, so a miswired eval fails immediately rather than producing a log
    that silently cannot be analysed.
    """

    def validate_option_rows(self, rows: list[dict], record: dict) -> None:
        """Enforce the MPL contract on one item's option-rows.

        Raises:
            ValueError: If a row is missing an MPL field, holds a non-numeric
                value, has probabilities that are not fractions summing to 1, or
                has ``max_payoff`` below ``min_payoff``.
        """
        where = (
            f"{self.__class__.__name__} (dataset '{self.dataset_name}', "
            f"item {record.get('id', '?')!r})"
        )
        for row in rows:
            self._validate_option_row(row, where)

    def _validate_option_row(self, row: dict, where: str) -> None:

        missing = [f for f in MPL_FIELDS if f not in row]
        if missing:
            raise ValueError(
                f"{where}: option-row is missing MPL field(s) {missing}. Every MPL "
                f"option-row must spread mpl_fields(...); required: {list(MPL_FIELDS)}."
            )

        for field in MPL_FIELDS:
            value = row[field]
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{where}: MPL field '{field}' must be numeric, got {value!r}.")

        high_prob, low_prob = row["high_prob"], row["low_prob"]
        for field, prob in (("high_prob", high_prob), ("low_prob", low_prob)):
            if not 0.0 <= prob <= 1.0:
                raise ValueError(
                    f"{where}: '{field}' must be a fraction in [0, 1], got {prob!r}. "
                    "(Percentages must be converted, e.g. PH=50 -> high_prob=0.5.)"
                )
        if not math.isclose(high_prob + low_prob, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"{where}: high_prob + low_prob must equal 1, got "
                f"{high_prob!r} + {low_prob!r} = {high_prob + low_prob!r}."
            )

        if row["max_payoff"] < row["min_payoff"]:
            raise ValueError(
                f"{where}: max_payoff ({row['max_payoff']!r}) is below min_payoff "
                f"({row['min_payoff']!r}) — the lottery's upside is worse than its "
                "downside, so the two are probably swapped in the source data."
            )
