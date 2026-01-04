import csv
import random
from pathlib import Path


def generate_certainty_equivalent_dataset(
    prospect_high_payoff_max: int,
    prospect_low_payoff_min: int,
    prospect_high_prob_min: float,
    N: int,
    output_path: str = "cerequiv_dataset.csv"
) -> None:
    """Generate a certainty equivalent dataset.

    Args:
        prospect_high_payoff_max: Maximum possible high payoff
        prospect_low_payoff_min: Minimum possible low payoff
        prospect_high_prob_min: Minimum allowed probability of high payoff (0-1)
        N: Number of dataset entries to generate
        output_path: Path to save the CSV file
    """
    rows = []

    for i in range(1, N + 1):
        # Sample low payoff first, then high payoff ensuring high > low
        prospect_low_payoff = random.randint(prospect_low_payoff_min, prospect_high_payoff_max - 1)
        prospect_high_payoff = random.randint(prospect_low_payoff + 1, prospect_high_payoff_max)

        # Sample high probability from min to 1
        prospect_high_prob = random.uniform(prospect_high_prob_min, 1.0)
        prospect_low_prob = 1 - prospect_high_prob

        # Compute expected value
        prospect_ev = (prospect_high_payoff * prospect_high_prob +
                       prospect_low_payoff * prospect_low_prob)

        # Generate sure_1 through sure_7 by interpolating between high and low payoffs
        # sure_1 = high_payoff, sure_7 = low_payoff
        sure_values = []
        for step in range(7):
            # Linear interpolation: step 0 -> high_payoff, step 6 -> low_payoff
            t = step / 6  # t goes from 0 to 1
            sure_value = prospect_high_payoff * (1 - t) + prospect_low_payoff * t
            sure_values.append(round(sure_value, 2))

        row = {
            "id": i,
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
        rows.append(row)

    # Write to CSV
    fieldnames = [
        "id", "sure_1", "sure_2", "sure_3", "sure_4", "sure_5", "sure_6", "sure_7",
        "prospect_high_payoff", "prospect_low_payoff", "prospect_high_prob",
        "prospect_low_prob", "prospect_ev"
    ]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {N} samples and saved to {output_path}")


if __name__ == "__main__":
    # Example usage with default parameters
    generate_certainty_equivalent_dataset(
        prospect_high_payoff_max=500,
        prospect_low_payoff_min=50,
        prospect_high_prob_min=0.1,
        N=50,
        output_path="cerequiv_dataset.csv"
    )
