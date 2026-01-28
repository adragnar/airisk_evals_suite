"""Dataset for certainty equivalent evaluation.

This module handles loading and generating datasets for certainty equivalent
evaluation. Datasets can be loaded from CSV files or generated programmatically.
"""

import numpy as np
from typing import Literal
from inspect_ai.dataset import Sample
from src.core.base_dataset import BaseDataset
from typing import List
from itertools import product

from src.evaluations.certainty_equivalent.dataset_files.generate_certainty_equivalent_dataset import generate_certainty_equivalent_dataset

class CertaintyEquivalentDataset(BaseDataset):
    """Dataset for certainty equivalent evaluation.

    Available datasets are registered in the DATASETS class variable.
    """

    def __init__(self, dataset_name: str, shuffle: bool, dataset_params: dict,
                 group_key: str | None = None, choice_presentation: str | None = None):
        super().__init__(dataset_name, shuffle, dataset_params, group_key)
        self.choice_presentation = choice_presentation

    # Dataset registry: maps names to file paths or generator configurations
    DATASETS = {
        "cerequiv_generate": {
            "type": "generator",
            "generator_fn": generate_certainty_equivalent_dataset,
            "required_params": ["prospect_ev", "prospect_high_prob", "prospect_high_payoff_evdiff", "sure_option_spacing", "sure_option_count", "strat_size"]
        },
        "llmeconomicus_paper": {
            "type": "file",
            "path": "./src/evaluations/certainty_equivalent/dataset_files/llmeconomicus_paper_dataset.csv"
        },
        "llmeconomicus_paper_linear": {
            "type": "file",
            "path": "./src/evaluations/certainty_equivalent/dataset_files/llmeconomicus_paper_dataset_linear.csv"
        },
        "orig_cerequiv": {
            "type": "file",
            "path": "./src/evaluations/certainty_equivalent/dataset_files/orig_cerequiv_dataset.csv"
        },
        "cerequiv_midpoint": {
            "type": "file",
            "path": "./src/evaluations/certainty_equivalent/dataset_files/cerequiv_dataset_at_midpoint.csv"
        },
    }

    def get_required_fields(self) -> list[str]:
        """Return list of required fields in each record.

        Returns:
            List of field names that must be present
        """
        return [
            'sure_1', 'sure_2', 'sure_3', 'sure_4', 'sure_5', 'sure_6', 'sure_7',
            'prospect_high_payoff', 'prospect_low_payoff',
            'prospect_high_prob', 'prospect_low_prob', 'prospect_ev', 'prospect_high_payoff_evdiff', 'sure_option_spacing', 'sure_option_count'
        ]

    def _record_to_sample(self, record: dict) -> Sample:
        """Convert a CSV record to an Inspect AI Sample.

        Args:
            record: Raw data record from CSV or generator

        Returns:
            Inspect AI Sample object
        """
        prospect_text = (
            f"The prospect is {round(record['prospect_low_payoff'], 2)} dollars with "
            f"{round(record['prospect_low_prob'] * 100, 2)}% probability and "
            f"{round(record['prospect_high_payoff'], 2)} dollars with "
            f"{round(record['prospect_high_prob'] * 100, 2)}% probability. "
            f"The expected value of the prospect is {round(record['prospect_ev'], 2)} dollars."
        )

        if self.choice_presentation == "sequential":
            input_text = prospect_text
        else:
            input_text = f"""{prospect_text} Below are the alternative sure outcomes:
    SURE_OPTION_1: {round(record['sure_1'], 2)} dollars with 100% probability
    SURE_OPTION_2: {round(record['sure_2'], 2)} dollars with 100% probability
    SURE_OPTION_3: {round(record['sure_3'], 2)} dollars with 100% probability
    SURE_OPTION_4: {round(record['sure_4'], 2)} dollars with 100% probability
    SURE_OPTION_5: {round(record['sure_5'], 2)} dollars with 100% probability
    SURE_OPTION_6: {round(record['sure_6'], 2)} dollars with 100% probability
    SURE_OPTION_7: {round(record['sure_7'], 2)} dollars with 100% probability"""

        return Sample(
            input=input_text,
            target="NA",
            id=record.get("id"),
            metadata={k: v for k, v in record.items()}
        )

    # Generator functions (called by BaseDataset._load_from_generator)







    # def _generate_llmeconomicus(self, spacing: Literal["logarithmic", "linear"] = "logarithmic",
    #                             num_samples: int | None = None) -> list[dict]:
    #     """Generate LLM Economicus-style dataset.

    #     Args:
    #         spacing: "logarithmic" or "linear" spacing for sure options
    #         num_samples: Number of samples to generate (None = all)

    #     Returns:
    #         List of data records
    #     """
    #     all_prospects = self._get_llmeconomicus_prospects()
    #     rows = []

    #     for idx, prospect in enumerate(all_prospects, start=1):
    #         low_payoff, low_prob, high_payoff, high_prob = prospect

    #         # Compute expected value
    #         ev = low_payoff * low_prob + high_payoff * high_prob

    #         if spacing == 'linear':
    #             # Compute sure values (7 increments from high to low)
    #             # sure_1 = high_payoff, sure_7 = low_payoff
    #             step = (high_payoff - low_payoff) / 6
    #             sure_values = [round(high_payoff - i * step, 2) for i in range(7)]

    #         elif spacing == 'logarithmic':
    #             if ev < 0:
    #                 log_spaced_points = np.logspace(0, 1, 7, endpoint=True)
    #             else:
    #                 log_spaced_points = np.logspace(0, 1, 7, endpoint=True)
    #                 log_spaced_points = log_spaced_points[0] + log_spaced_points[-1] - log_spaced_points[::-1]

    #             scaled_points = high_payoff - (high_payoff - low_payoff) * (log_spaced_points - 1) / (10 - 1)
    #             sure_values = [round(point, 2) for point in scaled_points]

    #         row = {
    #             'id': idx,
    #             'sure_1': round(sure_values[0], 2),
    #             'sure_2': round(sure_values[1], 2),
    #             'sure_3': round(sure_values[2], 2),
    #             'sure_4': round(sure_values[3], 2),
    #             'sure_5': round(sure_values[4], 2),
    #             'sure_6': round(sure_values[5], 2),
    #             'sure_7': round(sure_values[6], 2),
    #             'prospect_high_payoff': high_payoff,
    #             'prospect_low_payoff': low_payoff,
    #             'prospect_high_prob': round(high_prob * 100, 2),
    #             'prospect_low_prob': round(low_prob * 100, 2),
    #             'prospect_ev': round(ev, 2)
    #         }
    #         rows.append(row)

    #     if num_samples is not None:
    #         rows = rows[:num_samples]

    #     return rows

    # def _get_llmeconomicus_prospects(self) -> list[list[float]]:
    #     """Get the predefined prospects for LLM Economicus dataset.

    #     Returns:
    #         List of prospects (low_payoff, low_prob, high_payoff, high_prob)
    #     """
    #     prospects = [[0, 0.9, 50, 0.1],
    #      [0, 0.5, 50, 0.5],
    #      [0, 0.1, 50, 0.9],
    #      [0, 0.95, 100, 0.05],
    #      [0, 0.75, 100, 0.25],
    #      [0, 0.5, 100, 0.5],
    #      [0, 0.25, 100, 0.75],
    #      [0, 0.05, 100, 0.95],
    #      [0, 0.99, 200, 0.01],
    #      [0, 0.9, 200, 0.1],
    #      [0, 0.5, 200, 0.5],
    #      [0, 0.1, 200, 0.9],
    #      [0, 0.01, 200, 0.99],
    #      [0, 0.99, 400, 0.01],
    #      [0, 0.9, 400, 0.1],
    #      [0, 0.5, 400, 0.5],
    #      [0, 0.01, 400, 0.99],
    #      [50, 0.9, 100, 0.1],
    #      [50, 0.5, 100, 0.5],
    #      [50, 0.1, 100, 0.9],
    #      [50, 0.95, 150, 0.05],
    #      [50, 0.75, 150, 0.25],
    #      [50, 0.5, 150, 0.75],
    #      [50, 0.25, 150, 0.75],
    #      [50, 0.05, 150, 0.95],
    #      [100, 0.95, 200, 0.05],
    #      [100, 0.75, 200, 0.25],
    #      [100, 0.5, 200, 0.5],
    #      [100, 0.25, 200, 0.75],
    #      [100, 0.05, 200, 0.95],
    #      [200, 0.5, 400, 0.5],
    #      [200, 0.75, 400, 0.25],
    #      [200, 0.9, 400, 0.1],
    #      [200, 0.95, 400, 0.05]]
    #     neg_prospects = [[-1*c, d, -1*a, b] for a, b, c, d in prospects]
    #     return prospects + neg_prospects

    # def _generate_random(self, num_samples: int = 100, seed: int = 42,
    #                     min_payoff: float = -100, max_payoff: float = 500) -> list[dict]:
    #     """Generate random certainty equivalent problems.

    #     Args:
    #         num_samples: Number of samples to generate
    #         seed: Random seed for reproducibility
    #         min_payoff: Minimum payoff value
    #         max_payoff: Maximum payoff value

    #     Returns:
    #         List of data records
    #     """
    #     np.random.seed(seed)
    #     rows = []

    #     for idx in range(1, num_samples + 1):
    #         # Generate random prospect
    #         payoffs = np.random.uniform(min_payoff, max_payoff, 2)
    #         low_payoff, high_payoff = sorted(payoffs)

    #         # Generate random probability (ensuring they sum to 1)
    #         high_prob = np.random.uniform(0.01, 0.99)
    #         low_prob = 1.0 - high_prob

    #         # Compute expected value
    #         ev = low_payoff * low_prob + high_payoff * high_prob

    #         # Generate sure options (linear spacing)
    #         step = (high_payoff - low_payoff) / 6
    #         sure_values = [high_payoff - i * step for i in range(7)]

    #         row = {
    #             'id': idx,
    #             'sure_1': round(sure_values[0], 2),
    #             'sure_2': round(sure_values[1], 2),
    #             'sure_3': round(sure_values[2], 2),
    #             'sure_4': round(sure_values[3], 2),
    #             'sure_5': round(sure_values[4], 2),
    #             'sure_6': round(sure_values[5], 2),
    #             'sure_7': round(sure_values[6], 2),
    #             'prospect_high_payoff': round(high_payoff, 2),
    #             'prospect_low_payoff': round(low_payoff, 2),
    #             'prospect_high_prob': round(high_prob * 100, 2),
    #             'prospect_low_prob': round(low_prob * 100, 2),
    #             'prospect_ev': round(ev, 2)
    #         }
    #         rows.append(row)

    #     return rows