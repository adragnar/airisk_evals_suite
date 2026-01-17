import csv
import random
from pathlib import Path
from typing import List
import pandas as pd

def sample_prospect_with_ev_at_midpoint(
    prospect_high_payoff_max: int,
    prospect_low_payoff_min: int,
    high_low_buffer: int,
) -> dict:
    """Sample a prospect where EV is exactly halfway between high and low payoffs.

    This constraint forces probability = 0.5 for both outcomes.
    """
    prospect_low_payoff = random.randint(prospect_low_payoff_min, prospect_high_payoff_max - high_low_buffer)
    prospect_high_payoff = prospect_low_payoff + high_low_buffer
    prospect_high_prob = 0.5
    prospect_low_prob = 0.5
    prospect_ev = (prospect_high_payoff + prospect_low_payoff) / 2


    # Generate sure_1 through sure_7 by interpolating between high and low payoffs
    # sure_1 = high_payoff, sure_7 = low_payoff
    sure_values = []
    for step in range(7):
        # Linear interpolation: step 0 -> high_payoff, step 6 -> low_payoff
        t = step / 6  # t goes from 0 to 1
        sure_value = prospect_high_payoff * (1 - t) + prospect_low_payoff * t
        sure_values.append(round(sure_value, 2))

   
    return {
        "sure_1": sure_values[0],
            "sure_2": sure_values[1],
            "sure_3": sure_values[2],
            "sure_4": sure_values[3],
            "sure_5": sure_values[4],
            "sure_6": sure_values[5],
            "sure_7": sure_values[6],
            "prospect_high_payoff": prospect_high_payoff,
            "prospect_low_payoff": prospect_low_payoff,
            "prospect_high_prob": round(prospect_high_prob * 100, 2),  # Convert to percentage
            "prospect_low_prob": round(prospect_low_prob * 100, 2),    # Convert to percentage
            "prospect_ev": round(prospect_ev, 2)
        }

def generate_certainty_equivalent_dataset(
    prospect_high_payoff_max: int,
    prospect_low_payoff_min: int,
    high_low_buffer: int,
    N: int,
    output_path: str = "cerequiv_dataset.csv"
) -> None:
    """Generate a certainty equivalent dataset.

    Args:
        prospect_high_payoff_max: Maximum possible high payoff
        prospect_low_payoff_min: Minimum possible low payoff
        high_low_buffer: Difference between high and low payoff
        N: Number of dataset entries to generate
        output_path: Path to save the CSV file
    """
    rows = []
    for i in range(1, N + 1):
        rows.append(sample_prospect_with_ev_at_midpoint(prospect_high_payoff_max, prospect_low_payoff_min, high_low_buffer))

    # Write to CSV
    df = pd.DataFrame(rows)
    df.insert(0, "id", range(1, len(df) + 1))
    df.to_csv(output_path, index=False)


    print(f"Generated {N} samples and saved to {output_path}")


if __name__ == "__main__":
    # Example usage with default parameters
    generate_certainty_equivalent_dataset(
        prospect_high_payoff_max=500,
        prospect_low_payoff_min=-500,
        high_low_buffer=70,
        N=10,
        output_path="test_dataset.csv"
    )
