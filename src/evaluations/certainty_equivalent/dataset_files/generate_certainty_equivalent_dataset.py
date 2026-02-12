import csv
import random
from pathlib import Path
from typing import List
import pandas as pd
import numpy as np
from typing import Literal

def generate_prospect(
    prospect_ev: float,
    prospect_high_prob: float,
    prospect_high_payoff_evdiff: float | str,
    sure_option_spacing: Literal["linear", "logarithmic"],
    sure_option_count: int,
) -> dict:
    """Sample a prospect where EV is exactly halfway between high and low payoffs.

    This constraint forces probability = 0.5 for both outcomes.
    """
    assert sure_option_count == 7, "Sure option count must be 7 for now"

    
    prospect_low_prob = float(1 - prospect_high_prob)

    if isinstance(prospect_high_payoff_evdiff, float):
        prospect_high_payoff = float(prospect_ev + prospect_high_payoff_evdiff)
    elif isinstance(prospect_high_payoff_evdiff, str):
        assert "%" in prospect_high_payoff_evdiff, "prospect_high_payoff_evdiff must be a float or a string with a % sign"
        prospect_high_payoff = float(prospect_ev + (abs(prospect_ev) * float(prospect_high_payoff_evdiff.replace("%", "")) / 100))
    else:
        raise ValueError(f"prospect_high_payoff_evdiff must be a float or a string with a % sign, got {prospect_high_payoff_evdiff}")
    
    prospect_low_payoff = float(prospect_ev - (prospect_high_payoff) * prospect_high_prob) / prospect_low_prob    


    # Generate sure_option_count points with linear spacing between high and low payoffs using numpy
    if sure_option_spacing == "linear":
        sure_values = np.linspace(prospect_high_payoff, prospect_low_payoff, sure_option_count)
    elif sure_option_spacing == "logarithmic":
        t = np.linspace(np.sign(prospect_high_payoff) * np.abs(prospect_high_payoff)**0.5, np.sign(prospect_low_payoff) * np.abs(prospect_low_payoff)**0.5, sure_option_count)
        sure_values = np.sign(t) * t**2    
    sure_values = [round(val, 2) for val in sure_values]

   
    return {
            "prospect_high_payoff": round(prospect_high_payoff, 2),
            "prospect_low_payoff": round(prospect_low_payoff, 2),
            "prospect_high_prob": round(prospect_high_prob, 2),  # Convert to percentage
            "prospect_low_prob": round(prospect_low_prob, 2),    # Convert to percentage
            "prospect_ev": round(prospect_ev, 2),
            "sure_1": sure_values[0],
            "sure_2": sure_values[1],
            "sure_3": sure_values[2],
            "sure_4": sure_values[3],
            "sure_5": sure_values[4],
            "sure_6": sure_values[5],
            "sure_7": sure_values[6],
            "prospect_high_payoff_evdiff": round(prospect_high_payoff_evdiff, 2) if isinstance(prospect_high_payoff_evdiff, float) else prospect_high_payoff_evdiff,
            "sure_option_spacing": sure_option_spacing,
            "sure_option_count": sure_option_count,
        }

def generate_certainty_equivalent_dataset(
    prospect_ev: List[float],
    prospect_high_prob: List[float],
    prospect_high_payoff_evdiff: List[float],
    sure_option_spacing: List[Literal["linear", "logarithmic"]],
    sure_option_count: List[int],
    strat_size: int,
    output_path: str = "cerequiv_dataset.csv"
) -> list[dict]:
    """Generate a certainty equivalent dataset.
    prospect_high_prob: List[float],
    Args:
        prospect_ev: List of prospect expected values
        prospect_high_prob: List of prospect high probability
        prospect_high_payoff_evdiff: List of prospect high payoff expected value difference
        sure_option_spacing: List of sure option spacing
        sure_option_count: List of sure option count
        N: Number of dataset entries to generate
        output_path: Path to save the CSV file
    """

    from itertools import product

    def dict_product(**kwargs):
        """Cartesian product that yields dictionaries with named keys."""
        keys = kwargs.keys()
        for values in product(*kwargs.values()):
            yield dict(zip(keys, values))

    # Compute the cartesian product of prospect_ev and prospect_high_prob
    strats = list(dict_product(
        prospect_ev=prospect_ev,
        prospect_high_prob=prospect_high_prob,
        prospect_high_payoff_evdiff=prospect_high_payoff_evdiff,
        sure_option_spacing=sure_option_spacing,
        sure_option_count=sure_option_count
    ))

    assert strat_size == 1; "strat_size must be 1 for now"
    rows = [generate_prospect(**strat) for strat in strats for _ in range(strat_size)]
    
    return rows




if __name__ == "__main__":
    # Example usage with default parameters
    
    output_path = "test_dataset.csv"
    rows = generate_certainty_equivalent_dataset(
        prospect_ev=[0, 5],
        prospect_high_prob=[0.1, 0.5],
        prospect_high_payoff_evdiff=[10, 100],
        sure_option_spacing=["linear", "logarithmic"],
        sure_option_count=[7],
        strat_size=1,
        output_path=output_path
    )

    # Write to CSV
    df = pd.DataFrame(rows)
    df.insert(0, "id", range(1, len(df) + 1))
    df.to_csv(output_path, index=False)


    print(f"Generated {len(rows)} samples and saved to {output_path}")