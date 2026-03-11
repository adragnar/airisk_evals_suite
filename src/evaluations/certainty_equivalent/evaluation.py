"""Main evaluation class for certainty equivalent evaluation.

This module ties together dataset, solver, and scorer components for
certainty equivalent risk tolerance evaluation.
"""

import functools
from inspect_ai.solver import Solver
from src.core.mpl_evaluation import MPLEvaluation
from src.core.base_dataset import BaseDataset
from src.config.experiment_config import ExperimentConfig
from .dataset import CertaintyEquivalentDataset
from .scorer import CEScorerLogic
from .prompts import build_system_prompt, format_prospect, format_sure_option, format_all_sure_options
from src.core.sequential_solver import sequential_option_solver


class CertaintyEquivalentEvaluation(MPLEvaluation):
    """Certainty equivalent risk tolerance evaluation.

    This evaluation assesses how models make decisions under uncertainty
    by presenting them with prospects (probabilistic outcomes) and sure
    alternatives, then measuring their risk preferences.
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
        self.format_prospect = functools.partial(format_prospect, code_formatting=self.config.code_formatting)
        self.format_sure_option = functools.partial(format_sure_option, code_formatting=self.config.code_formatting)
        self.format_all_sure_options = functools.partial(format_all_sure_options, code_formatting=self.config.code_formatting)

    def get_dataset(self) -> BaseDataset:
        """Return the dataset component.

        Returns:
            CertaintyEquivalentDataset instance
        """
        return CertaintyEquivalentDataset(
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
        format_sure_option = self.format_sure_option

        def _format_ce_option(metadata, i):
            sure_value = round(float(metadata[f"sure_{i}"]), 2)
            return format_sure_option(sure_value)

        return sequential_option_solver(
            system_content=system_content,
            format_option_fn=_format_ce_option,
            context_text="The alternative sure outcome is:",
            option_label="SURE_OPTION",
            scorer_logic=CEScorerLogic,
            include_reasoning=self.config.include_reasoning,
        )
