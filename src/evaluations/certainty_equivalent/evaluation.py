"""Main evaluation class for certainty equivalent evaluation.

This module ties together dataset, solver, and scorer components for
certainty equivalent risk tolerance evaluation.
"""

from inspect_ai.solver import system_message, prompt_template, generate, Solver
from inspect_ai.scorer import Scorer, grouped, MetricProtocol
from src.core.base_evaluation import BaseEvaluation
from src.core.base_dataset import BaseDataset
from src.config.experiment_config import ExperimentConfig
from .dataset import CertaintyEquivalentDataset
from .scorer import certainty_equivalent_scorer, accuracy_ftr
from .prompts import (
    TASK_INSTRUCTIONS, ANSWER_FORMAT,
    SEQUENTIAL_TASK_INSTRUCTIONS, SEQUENTIAL_ANSWER_FORMAT,
    JSON_ANSWER_FORMAT, JSON_SEQUENTIAL_ANSWER_FORMAT,
)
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
            code_formatting=self.config.code_formatting,
        )

    def get_solver(self) -> list[Solver]:
        """Return the solver chain.

        Returns:
            List of Inspect AI Solver components
        """
        is_json = self.config.code_formatting == "json"

        if self.config.choice_presentation == "sequential":
            task_instr = SEQUENTIAL_TASK_INSTRUCTIONS
            answer_fmt = JSON_SEQUENTIAL_ANSWER_FORMAT if is_json else SEQUENTIAL_ANSWER_FORMAT
            system_content = task_instr + "\n\n" + answer_fmt
            return [sequential_ce_solver(system_content, code_formatting=self.config.code_formatting)]
        else:
            task_instr = TASK_INSTRUCTIONS
            answer_fmt = JSON_ANSWER_FORMAT if is_json else ANSWER_FORMAT
            system_content = task_instr + "\n\n" + answer_fmt
            return [
                system_message(system_content),
                prompt_template("{prompt}"),
                generate()
            ]

    def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]:
        """Return the list of (scorer, metrics_dict) tuples.

        Returns:
            List of (scorer, metrics_dict) tuples
        """

        scorers = [certainty_equivalent_scorer(choice_presentation=self.config.choice_presentation)]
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
