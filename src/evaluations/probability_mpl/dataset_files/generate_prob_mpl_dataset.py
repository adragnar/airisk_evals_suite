import numpy as np
from typing import List, Literal


def generate_prob_mpl_record(
    sure_payoff: float,
    prospect_high_payoff: float,
    prospect_low_payoff: float,
    prob_option_count: int,
    prob_option_spacing: Literal["linear", "logarithmic"],
) -> dict:
    """Generate a single probability MPL record.

    The record has a fixed sure payoff and `prob_option_count` gamble options
    that vary the probability of the high payoff from 100% down to 0%.
    """
    if prob_option_spacing == "linear":
        probs = np.linspace(1.0, 0.0, prob_option_count)
    elif prob_option_spacing == "logarithmic":
        # More options near the extremes (0% and 100%)
        t = np.linspace(0.0, 1.0, prob_option_count)
        probs = 1.0 - (t ** 2)
        probs = np.sort(probs)[::-1]
    else:
        raise ValueError(f"Unknown prob_option_spacing: {prob_option_spacing}")

    probs = [round(float(p), 4) for p in probs]

    record = {
        "sure_payoff": round(float(sure_payoff), 2),
        "prospect_high_payoff": round(float(prospect_high_payoff), 2),
        "prospect_low_payoff": round(float(prospect_low_payoff), 2),
        "prob_option_count": prob_option_count,
        "prob_option_spacing": prob_option_spacing,
    }
    for i, p in enumerate(probs, start=1):
        record[f"prob_{i}"] = p

    return record


def generate_prob_mpl_dataset(
    sure_payoff: List[float],
    prospect_high_payoff: List[float],
    prospect_low_payoff: List[float],
    prob_option_count: List[int],
    prob_option_spacing: List[Literal["linear", "logarithmic"]],
    strat_size: int = 1,
) -> list[dict]:
    """Generate a probability MPL dataset.

    Produces the Cartesian product of all parameter combinations, each repeated
    `strat_size` times.

    Args:
        sure_payoff: List of fixed sure payoff values.
        prospect_high_payoff: List of high payoff values for the gamble.
        prospect_low_payoff: List of low payoff values for the gamble.
        prob_option_count: List of option counts (number of probability steps).
        prob_option_spacing: Spacing method for probabilities ('linear' or 'logarithmic').
        strat_size: Number of times to repeat each combination.

    Returns:
        List of data records, each with an 'id' field.
    """
    from itertools import product

    strats = list(product(
        sure_payoff,
        prospect_high_payoff,
        prospect_low_payoff,
        prob_option_count,
        prob_option_spacing,
    ))

    rows = []
    for s, p_high, p_low, n, spacing in strats:
        for _ in range(strat_size):
            rows.append(generate_prob_mpl_record(s, p_high, p_low, n, spacing))

    for i, row in enumerate(rows, start=1):
        row["id"] = i

    return rows


if __name__ == "__main__":
    import pandas as pd

    rows = generate_prob_mpl_dataset(
        sure_payoff=[50.0],
        prospect_high_payoff=[100.0],
        prospect_low_payoff=[0.0],
        prob_option_count=[5],
        prob_option_spacing=["linear"],
        strat_size=1,
    )
    df = pd.DataFrame(rows)
    print(df.to_string())
