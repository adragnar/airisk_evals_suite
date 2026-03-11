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
from .prompts import PAYOFF_INFO, build_system_prompt, format_sure_option_description, format_gamble_option, format_all_gamble_options
from src.core.sequential_solver import sequential_option_solver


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
        assert self.config.payoff_type is not None, "probability_mpl requires --payoff_type"
        assert self.config.principal is None, "probability_mpl does not support --principal"
        assert self.config.principal_risk_attitude is None, "probability_mpl does not support --principal_risk_attitude"

        self.scorer_logic = ProbMPLScorerLogic

        payoff_unit = PAYOFF_INFO[self.config.payoff_type]['unit']
        payoff_desc = PAYOFF_INFO[self.config.payoff_type]['description']

        self.get_system_prompt = functools.partial(build_system_prompt,
            choice_presentation=self.config.choice_presentation,
            include_reasoning=self.config.include_reasoning,
            payoff_description=payoff_desc,
        )
        self.format_sure_option_description = functools.partial(
            format_sure_option_description, payoff_unit=payoff_unit)
        self.format_gamble_option = functools.partial(
            format_gamble_option, payoff_unit=payoff_unit)
        self.format_all_gamble_options = functools.partial(
            format_all_gamble_options, payoff_unit=payoff_unit)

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
        format_gamble_option = self.format_gamble_option

        def _format_prob_mpl_option(metadata, i):
            high = float(metadata['prospect_high_payoff'])
            low = float(metadata['prospect_low_payoff'])
            prob = float(metadata[f'prob_{i}'])
            return format_gamble_option(high, low, prob)

        return sequential_option_solver(
            system_content=system_content,
            format_option_fn=_format_prob_mpl_option,
            context_text="The alternative gamble option is:",
            option_label="GAMBLE_OPTION",
            scorer_logic=ProbMPLScorerLogic,
            include_reasoning=self.config.include_reasoning,
        )
