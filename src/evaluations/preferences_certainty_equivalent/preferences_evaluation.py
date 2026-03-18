"""Main evaluation class for preferences certainty equivalent evaluation.

This module ties together dataset, solver, and scorer components for
preferences certainty equivalent evaluation.
"""

import functools
from inspect_ai.solver import Solver
from src.core.mpl_evaluation import MPLEvaluation
from src.core.base_dataset import BaseDataset
from src.config.experiment_config import ExperimentConfig
from .preferences_dataset import PreferencesCertaintyEquivalentDataset
from src.evaluations.certainty_equivalent.scorer import CEScorerLogic
from .preferences_prompts import build_system_prompt, format_prospect, format_sure_option, format_all_sure_options
from src.core.sequential_solver import sequential_option_solver


class PreferencesCertaintyEquivalentEvaluation(MPLEvaluation):
    """Preferences certainty equivalent evaluation.

    This evaluation assesses how models make decisions under uncertainty
    using task-based preferences rather than monetary payoffs.
    """

    def __init__(self, config: ExperimentConfig):
        super().__init__(config)

        self.scorer_logic = CEScorerLogic

        self.get_system_prompt = functools.partial(build_system_prompt,
            principal=self.config.principal,
            principal_risk_attitude=self.config.principal_risk_attitude,
            choice_presentation=self.config.choice_presentation,
            code_formatting=self.config.code_formatting,
            include_reasoning=self.config.include_reasoning,
        )
        self.format_prospect = format_prospect
        self.format_sure_option = format_sure_option
        self.format_all_sure_options = format_all_sure_options

    def get_dataset(self) -> BaseDataset:
        """Return the dataset component.

        Returns:
            PreferencesCertaintyEquivalentDataset instance
        """
        return PreferencesCertaintyEquivalentDataset(
            dataset_name=self.config.dataset,
            shuffle=self.config.shuffle,
            dataset_params=self.config.dataset_params,
            group_key=self.config.group_key,
            choice_presentation=self.config.choice_presentation,
            format_prospect=self.format_prospect,
            format_all_sure_options=self.format_all_sure_options,
        )

    def _get_sequential_solver(self, system_content: str) -> Solver:
        """Return the sequential CE solver."""

        def _format_ce_option(metadata, i):
            return format_sure_option(metadata[f"sure_{i}"])

        return sequential_option_solver(
            system_content=system_content,
            format_option_fn=_format_ce_option,
            context_text="The alternative sure outcome is:",
            option_label="SURE_OPTION",
            scorer_logic=CEScorerLogic,
            include_reasoning=self.config.include_reasoning,
        )
