import csv
import random
from pathlib import Path


def _sample_prospect_with_ev_sign(
    prospect_high_payoff_max: int,
    prospect_low_payoff_min: int,
    prospect_high_prob_min: float,
    high_low_buffer: int,
    positive_ev: bool,
) -> tuple[int, int, float, float, float]:
    """Sample prospects until one matches the desired EV sign."""
    while True:
        prospect_low_payoff = random.randint(prospect_low_payoff_min, prospect_high_payoff_max - high_low_buffer)
        prospect_high_payoff = random.randint(prospect_low_payoff + high_low_buffer, prospect_high_payoff_max)
        prospect_high_prob = random.uniform(prospect_high_prob_min, 1.0)
        prospect_low_prob = 1 - prospect_high_prob
        prospect_ev = (prospect_high_payoff * prospect_high_prob +
                       prospect_low_payoff * prospect_low_prob)
        if (positive_ev and prospect_ev > 0) or (not positive_ev and prospect_ev < 0):
            return prospect_high_payoff, prospect_low_payoff, prospect_high_prob, prospect_low_prob, prospect_ev


def generate_certainty_equivalent_dataset(
    prospect_high_payoff_max: int,
    prospect_low_payoff_min: int,
    prospect_high_prob_min: float,
    high_low_buffer: int,
    N: int,
    output_path: str = "cerequiv_dataset.csv"
) -> None:
    """Generate a certainty equivalent dataset.

    Args:
        prospect_high_payoff_max: Maximum possible high payoff
        prospect_low_payoff_min: Minimum possible low payoff
        prospect_high_prob_min: Minimum allowed probability of high payoff (0-1)
        high_low_buffer: Buffer between high and low payoff
        N: Number of dataset entries to generate
        output_path: Path to save the CSV file
    """
    rows = []

    for i in range(1, N + 1):
        # First half positive EV, second half negative EV
        positive_ev = i <= N // 2
        prospect_high_payoff, prospect_low_payoff, prospect_high_prob, prospect_low_prob, prospect_ev = \
            _sample_prospect_with_ev_sign(
                prospect_high_payoff_max, prospect_low_payoff_min,
                prospect_high_prob_min, high_low_buffer, positive_ev
            )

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
        prospect_low_payoff_min=-500,
        prospect_high_prob_min=0.1,
        high_low_buffer=35,
        N=150,
        output_path="cerequiv_dataset.csv"
    )
