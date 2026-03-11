"""Main evaluation class for probability MPL evaluation.

This module ties together dataset, solver, and scorer components for
probability MPL risk tolerance evaluation. Unlike certainty equivalent
which varies sure option values, this evaluation varies gamble probabilities
against a fixed sure option.
"""

import functools
from inspect_ai.solver import Solver
from src.core.mpl_evaluation import MPLEvaluation
from src.core.base_dataset import BaseDataset
from src.config.experiment_config import ExperimentConfig
from .dataset import ProbabilityMPLDataset
from .scorer import ProbMPLScorerLogic
from .prompts import build_system_prompt, format_sure_option_description, format_gamble_option, format_all_gamble_options
from .solver import sequential_prob_mpl_solver


class ProbabilityMPLEvaluation(MPLEvaluation):
    """Probability MPL risk tolerance evaluation.

    This evaluation assesses how models make decisions under uncertainty
    by presenting them with a fixed sure option and gamble alternatives
    with varying probabilities, then measuring their risk preferences.
    """

    def __init__(self, config: ExperimentConfig):
        super().__init__(config)

        if self.config.code_formatting is not None and self.config.code_formatting != "standard":
            raise ValueError(
                f"probability_mpl does not support code_formatting='{self.config.code_formatting}'. "
                f"Only standard text format is supported (omit --code_formatting or use 'standard')."
            )
        if self.config.payoff_type is not None:
            raise ValueError(
                f"probability_mpl does not support --payoff_type (got '{self.config.payoff_type}'). "
                f"This parameter is only used by resource_certainty_equivalent."
            )

        self.scorer_logic = ProbMPLScorerLogic

        self.get_system_prompt = functools.partial(build_system_prompt,
            principal=self.config.principal,
            principal_risk_attitude=self.config.principal_risk_attitude,
            choice_presentation=self.config.choice_presentation,
            include_reasoning=self.config.include_reasoning,
        )
        self.format_sure_option_description = format_sure_option_description
        self.format_gamble_option = format_gamble_option
        self.format_all_gamble_options = format_all_gamble_options

    def get_dataset(self) -> BaseDataset:
        """Return the dataset component.

        Returns:
            ProbabilityMPLDataset instance
        """
        return ProbabilityMPLDataset(
            dataset_name=self.config.dataset,
            shuffle=self.config.shuffle,
            dataset_params=self.config.dataset_params,
            group_key=self.config.group_key,
            choice_presentation=self.config.choice_presentation,
            format_sure_option_description=self.format_sure_option_description,
            format_all_gamble_options=self.format_all_gamble_options,
        )

    def _get_sequential_solver(self, system_content: str) -> Solver:
        """Return the sequential probability MPL solver."""
        return sequential_prob_mpl_solver(
            system_content,
            format_gamble_option=self.format_gamble_option,
            include_reasoning=self.config.include_reasoning,
        )
