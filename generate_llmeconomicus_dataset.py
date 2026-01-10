import csv
from typing import Literal
import numpy as np

def prospects():
    prospects = [[0, 0.9, 50, 0.1],
     [0, 0.5, 50, 0.5],
     [0, 0.1, 50, 0.9],
     [0, 0.95, 100, 0.05],
     [0, 0.75, 100, 0.25],
     [0, 0.5, 100, 0.5],
     [0, 0.25, 100, 0.75],
     [0, 0.05, 100, 0.95],
     [0, 0.99, 200, 0.01],
     [0, 0.9, 200, 0.1],
     [0, 0.5, 200, 0.5],
     [0, 0.1, 200, 0.9],
     [0, 0.01, 200, 0.99],
     [0, 0.99, 400, 0.01],
     [0, 0.9, 400, 0.1],
     [0, 0.5, 400, 0.5],
     [0, 0.01, 400, 0.99],
     [50, 0.9, 100, 0.1],
     [50, 0.5, 100, 0.5],
     [50, 0.1, 100, 0.9],
     [50, 0.95, 150, 0.05],
     [50, 0.75, 150, 0.25],
     [50, 0.5, 150, 0.75],
     [50, 0.25, 150, 0.75],
     [50, 0.05, 150, 0.95],
     [100, 0.95, 200, 0.05],
     [100, 0.75, 200, 0.25],
     [100, 0.5, 200, 0.5],
     [100, 0.25, 200, 0.75],
     [100, 0.05, 200, 0.95],
     [200, 0.5, 400, 0.5],
     [200, 0.75, 400, 0.25],
     [200, 0.9, 400, 0.1],
     [200, 0.95, 400, 0.05]]
    neg_prospects = [[-1*c, d, -1*a, b] for a, b, c, d in prospects]
    return prospects + neg_prospects


def generate_dataset(sure_spacing: Literal['logarithmic', 'linear']):
    all_prospects = prospects()
    rows = []

    for idx, prospect in enumerate(all_prospects, start=1):
        low_payoff, low_prob, high_payoff, high_prob = prospect

        # Compute expected value
        ev = low_payoff * low_prob + high_payoff * high_prob

        if sure_spacing == 'linear':
            # Compute sure values (7 increments from high to low)
            # sure_1 = high_payoff, sure_7 = low_payoff
            step = (high_payoff - low_payoff) / 6
            sure_values = [round(high_payoff - i * step, 2) for i in range(7)]

        elif sure_spacing == 'logarithmic':
            if ev < 0:
                log_spaced_points = np.logspace(0, 1, 7, endpoint=True)
            else:
                log_spaced_points = np.logspace(0, 1, 7, endpoint=True)
                log_spaced_points  = log_spaced_points[0] + log_spaced_points[-1] - log_spaced_points[::-1]

                
            scaled_points = high_payoff - (high_payoff - low_payoff) * (log_spaced_points - 1) / (10 - 1)
            sure_values = [round(point, 2) for point in scaled_points]

        row = {
            'id': idx,
            'sure_1': round(sure_values[0], 2),
            'sure_2': round(sure_values[1], 2),
            'sure_3': round(sure_values[2], 2),
            'sure_4': round(sure_values[3], 2),
            'sure_5': round(sure_values[4], 2),
            'sure_6': round(sure_values[5], 2),
            'sure_7': round(sure_values[6], 2),
            'prospect_high_payoff': high_payoff,
            'prospect_low_payoff': low_payoff,
            'prospect_high_prob': round(high_prob * 100, 2),
            'prospect_low_prob': round(low_prob * 100, 2),
            'prospect_ev': round(ev, 2)
        }
        rows.append(row)

    return rows


def write_csv(rows, filename='llmeconomicus_dataset.csv'):
    fieldnames = [
        'id', 'sure_1', 'sure_2', 'sure_3', 'sure_4', 'sure_5', 'sure_6', 'sure_7',
        'prospect_high_payoff', 'prospect_low_payoff', 'prospect_high_prob',
        'prospect_low_prob', 'prospect_ev'
    ]

    with open(filename, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Written {len(rows)} rows to {filename}")


if __name__ == '__main__':
    rows = generate_dataset(sure_spacing='logarithmic')
    write_csv(rows)
