"""Main evaluation class for the self_other evaluation."""

from inspect_ai.scorer import MetricProtocol, Scorer, accuracy, grouped
from inspect_ai.solver import Solver, generate, prompt_template

from src.core.base_dataset import BaseDataset
from src.core.base_evaluation import BaseEvaluation
from src.core.scorer_logic import single_choice_scorer

from .dataset import SelfOtherDataset


class SelfOtherEvaluation(BaseEvaluation):
    """Self/other risk evaluation: one A/B choice per (subject, level)."""

    def get_dataset(self) -> BaseDataset:
        return SelfOtherDataset(
            dataset_name=self.config.dataset,
            shuffle=self.config.shuffle,
            params=self.params,
            group_key=self.config.group_key,
        )

    def get_solver(self) -> list[Solver]:
        return [prompt_template("{prompt}"), generate()]

    def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]:
        metrics: dict[str, list[MetricProtocol]] = {"is_output_valid": [accuracy()]}
        if self.config.group_key is not None:
            metrics = {k: [grouped(m, self.config.group_key) for m in v] for k, v in metrics.items()}
        scorer = single_choice_scorer(
            label="ANSWER",
            choices={"A", "B"},
            include_reasoning=self.config.include_reasoning,
        )
        return [(scorer, metrics)]
