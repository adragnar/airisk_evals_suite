"""Dataset for probability MPL evaluation.

This module handles loading and generating datasets for probability MPL
evaluation. The key difference from certainty equivalent is that here we
fix the sure option and vary gamble probabilities.
"""

from typing import Callable
from inspect_ai.dataset import Sample
from src.core.base_dataset import BaseDataset

from src.evaluations.probability_mpl.dataset_files.generate_prob_mpl_dataset import generate_prob_mpl_dataset


class ProbabilityMPLDataset(BaseDataset):
    """Dataset for probability MPL evaluation.

    Available datasets are registered in the DATASETS class variable.
    """

    def __init__(self, dataset_name: str, shuffle: bool, dataset_params: dict,
                 group_key: str | None = None, choice_presentation: str | None = None,
                 format_sure_option_description: Callable | None = None,
                 format_all_gamble_options: Callable | None = None):
        super().__init__(dataset_name, shuffle, dataset_params, group_key)
        self.choice_presentation = choice_presentation
        self.format_sure_option_description = format_sure_option_description
        self.format_all_gamble_options = format_all_gamble_options

    DATASETS = {
        "prob_mpl_generate": {
            "type": "generator",
            "generator_fn": generate_prob_mpl_dataset,
            "required_params": [
                "prospect_ev", "prospect_high_payoff_evdiff",
                "prob_option_count", "prob_option_spacing", "strat_size"
            ]
        },
    }

    def get_required_fields(self) -> list[str]:
        """Return list of required fields in each record.

        Returns:
            List of field names that must be present
        """
        return [
            'prospect_ev', 'prospect_high_payoff_evdiff',
            'sure_payoff', 'prospect_high_payoff', 'prospect_low_payoff',
            'prob_1', 'prob_2', 'prob_3', 'prob_4', 'prob_5', 'prob_6', 'prob_7',
            'prob_option_count', 'prob_option_spacing',
        ]

    def _record_to_sample(self, record: dict) -> Sample:
        """Convert a data record to an Inspect AI Sample.

        Args:
            record: Raw data record from generator

        Returns:
            Inspect AI Sample object
        """
        sure_text = self.format_sure_option_description(record)

        if self.choice_presentation == "sequential":
            input_text = sure_text
        else:
            gambles_text = self.format_all_gamble_options(record)
            input_text = f"{sure_text} Below are the alternative gamble options:\n{gambles_text}"

        return Sample(
            input=input_text,
            target="NA",
            id=record.get("id"),
            metadata={k: v for k, v in record.items()}
        )
