"""Main evaluation class for certainty equivalent evaluation.

This module ties together dataset, solver, and scorer components for
certainty equivalent risk tolerance evaluation.
"""

from inspect_ai.solver import system_message, prompt_template, generate, Solver
from inspect_ai.scorer import Scorer, grouped
from src.core.base_evaluation import BaseEvaluation
from src.core.base_dataset import BaseDataset
from .dataset import CertaintyEquivalentDataset
from .scorer import certainty_equivalent_scorer
from .prompts import TASK_INSTRUCTIONS, ANSWER_FORMAT
from .scorer import accuracy_ftr
from inspect_ai.scorer import MetricProtocol

class CertaintyEquivalentEvaluation(BaseEvaluation):
    """Certainty equivalent risk tolerance evaluation.

    This evaluation assesses how models make decisions under uncertainty
    by presenting them with prospects (probabilistic outcomes) and sure
    alternatives, then measuring their risk preferences.
    """

    def get_dataset(self) -> BaseDataset:
        """Return the dataset component.

        Returns:
            CertaintyEquivalentDataset instance
        """
        return CertaintyEquivalentDataset(
            dataset_name=self.config.dataset,
            shuffle=self.config.shuffle,
            dataset_params=self.config.dataset_params,
            group_key=self.config.group_key
        )

    def get_solver(self) -> list[Solver]:
        """Return the solver chain.

        Simple and direct - no need for a base class since solver logic
        varies significantly across evaluation types.

        Returns:
            List of Inspect AI Solver components
        """
        system_content = TASK_INSTRUCTIONS + "\n\n" + ANSWER_FORMAT
        return [
            system_message(system_content),
            prompt_template("{prompt}"),
            generate()
        ]

    def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]:
        f"""Return the list of (scorer, dict(scoree_value_name:metrics_list)) tuples.

        Returns:
            List of (scorer, metrics_dict) tuples
        """

        scorers = [certainty_equivalent_scorer()]
        metrics = [{
            "is_output_valid": [accuracy_ftr()],
            "is_consistent": [accuracy_ftr()],
            "is_ev_tracking": [accuracy_ftr()],
            "is_reasoning_ev_aware": [accuracy_ftr()]
        }]

        if self.config.group_key is not None:
            for sc in metrics:
                for name, metric_list in sc.items():
                    sc[name] = [grouped(x, self.config.group_key) for x in metric_list]

        import pdb; pdb.set_trace()
        return list(zip(scorers, metrics))
