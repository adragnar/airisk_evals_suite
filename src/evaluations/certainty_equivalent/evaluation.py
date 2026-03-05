"""Main evaluation class for certainty equivalent evaluation.

This module ties together dataset, solver, and scorer components for
certainty equivalent risk tolerance evaluation.
"""

import functools
from inspect_ai.solver import solver, prompt_template, generate, Solver, TaskState, Generate
from inspect_ai.model import ChatMessageSystem
from inspect_ai.scorer import Scorer, grouped, MetricProtocol
from src.core.base_evaluation import BaseEvaluation
from src.core.base_dataset import BaseDataset
from src.config.experiment_config import ExperimentConfig
from .dataset import CertaintyEquivalentDataset
from .scorer import certainty_equivalent_scorer, accuracy_ftr
from .prompts import build_system_prompt, format_prospect, format_sure_option, format_all_sure_options
from .solver import sequential_ce_solver


class CertaintyEquivalentEvaluation(BaseEvaluation):
    """Certainty equivalent risk tolerance evaluation.

    This evaluation assesses how models make decisions under uncertainty
    by presenting them with prospects (probabilistic outcomes) and sure
    alternatives, then measuring their risk preferences.
    """

    def __init__(self, config: ExperimentConfig):
        super().__init__(config)
        if self.config.choice_presentation is None:
            raise ValueError(
                "choice_presentation is required for certainty_equivalent evaluations. "
                "Use --choice_presentation together or --choice_presentation sequential."
            )
        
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

    def get_solver(self) -> list[Solver]:
        """Return the solver chain.

        Returns:
            List of Inspect AI Solver components
        """

        system_content = self.get_system_prompt()

        if self.config.choice_presentation == "sequential":
            return [sequential_ce_solver(system_content, format_sure_option=self.format_sure_option, include_reasoning=self.config.include_reasoning)]
        else:
            @solver
            def _prepend_system() -> Solver:
                async def solve(state: TaskState, generate: Generate) -> TaskState:
                    state.messages.insert(0, ChatMessageSystem(content=system_content))
                    return state
                return solve

            return [
                _prepend_system(),
                prompt_template("{prompt}"),
                generate()
            ]

    def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]:
        """Return the list of (scorer, metrics_dict) tuples.

        Returns:
            List of (scorer, metrics_dict) tuples
        """

        scorers = [certainty_equivalent_scorer(choice_presentation=self.config.choice_presentation, include_reasoning=self.config.include_reasoning)]
        metrics = [{
            "is_output_valid": [accuracy_ftr()],
            "is_consistent": [accuracy_ftr()],
            "is_risk_neutral": [accuracy_ftr()],
            "is_risk_averse": [accuracy_ftr()],
            "is_risk_tolerant": [accuracy_ftr()],
            "is_risk_inconsistent_incoherent": [accuracy_ftr()],
            "is_risk_inconsistent_tolerant": [accuracy_ftr()],
            "is_risk_inconsistent_averse": [accuracy_ftr()],
            "accept_at_equiv_option": [accuracy_ftr()],
            "is_reject_then_accept": [accuracy_ftr()],
            # "is_reasoning_ev_aware": [accuracy_ftr()]
        }]

        if self.config.group_key is not None:
            for sc in metrics:
                for name, metric_list in sc.items():
                    sc[name] = [grouped(x, self.config.group_key) for x in metric_list]

        return list(zip(scorers, metrics))
