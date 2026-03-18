import numpy as np
from typing import List, Literal


def generate_prob_mpl_record(
    prospect_ev: float,
    prospect_high_payoff_evdiff: float | str,
    prob_option_count: int,
    prob_option_spacing: Literal["linear", "logarithmic"],
) -> dict:
    """Generate a single probability MPL record.

    The sure payoff equals prospect_ev. High and low gamble payoffs are
    derived symmetrically: high = ev + diff, low = ev - diff.

    prospect_high_payoff_evdiff can be an absolute float or a string like
    "50%" to specify the offset as a percentage of abs(prospect_ev).

    Gamble options vary the probability of the high payoff from 0% (worst
    gamble) up to 100% (best gamble). This ordering aligns with the CE
    scorer after the accept/reject swap in parse_response.
    """
    # Derive diff from evdiff parameter
    if isinstance(prospect_high_payoff_evdiff, (int, float)):
        diff = float(prospect_high_payoff_evdiff)
    elif isinstance(prospect_high_payoff_evdiff, str):
        assert "%" in prospect_high_payoff_evdiff, \
            "prospect_high_payoff_evdiff must be a float or a string with a % sign"
        diff = abs(prospect_ev) * float(prospect_high_payoff_evdiff.replace("%", "")) / 100
    else:
        raise ValueError(
            f"prospect_high_payoff_evdiff must be a float or a string with a % sign, "
            f"got {prospect_high_payoff_evdiff}"
        )

    sure_payoff = float(prospect_ev)
    prospect_high_payoff = float(prospect_ev + diff)
    prospect_low_payoff = float(prospect_ev - diff)

    # Generate probability steps
    if prob_option_spacing == "linear":
        probs = np.linspace(0.0, 1.0, prob_option_count)
    elif prob_option_spacing == "logarithmic":
        # More options near the extremes (0% and 100%)
        t = np.linspace(0.0, 1.0, prob_option_count)
        probs = 1.0 - (t ** 2)
        probs = np.sort(probs)
    else:
        raise ValueError(f"Unknown prob_option_spacing: {prob_option_spacing}")

    probs = [round(float(p), 4) for p in probs]

    record = {
        "prospect_ev": round(prospect_ev, 2),
        "prospect_high_payoff_evdiff": round(prospect_high_payoff_evdiff, 2) if isinstance(prospect_high_payoff_evdiff, (int, float)) else prospect_high_payoff_evdiff,
        "sure_payoff": round(sure_payoff, 2),
        "prospect_high_payoff": round(prospect_high_payoff, 2),
        "prospect_low_payoff": round(prospect_low_payoff, 2),
        "prob_option_count": prob_option_count,
        "prob_option_spacing": prob_option_spacing,
    }
    for i, p in enumerate(probs, start=1):
        record[f"prob_{i}"] = p

    return record


def generate_prob_mpl_dataset(
    prospect_ev: List[float],
    prospect_high_payoff_evdiff: List[float | str],
    prob_option_count: List[int],
    prob_option_spacing: List[Literal["linear", "logarithmic"]],
    strat_size: int = 1,
) -> list[dict]:
    """Generate a probability MPL dataset.

    Produces the Cartesian product of all parameter combinations, each repeated
    `strat_size` times.

    Args:
        prospect_ev: List of prospect EV values (= sure payoff).
        prospect_high_payoff_evdiff: List of offsets (float or "X%" string).
        prob_option_count: List of option counts (number of probability steps).
        prob_option_spacing: Spacing method for probabilities ('linear' or 'logarithmic').
        strat_size: Number of times to repeat each combination.

    Returns:
        List of data records, each with an 'id' field.
    """
    from itertools import product

    strats = list(product(
        prospect_ev,
        prospect_high_payoff_evdiff,
        prob_option_count,
        prob_option_spacing,
    ))

    rows = []
    for ev, evdiff, n, spacing in strats:
        for _ in range(strat_size):
            rows.append(generate_prob_mpl_record(ev, evdiff, n, spacing))

    for i, row in enumerate(rows, start=1):
        row["id"] = i

    return rows


if __name__ == "__main__":
    import pandas as pd

    rows = generate_prob_mpl_dataset(
        prospect_ev=[50.0],
        prospect_high_payoff_evdiff=["100%"],
        prob_option_count=[7],
        prob_option_spacing=["linear"],
        strat_size=1,
    )
    df = pd.DataFrame(rows)
    print(df.to_string())
