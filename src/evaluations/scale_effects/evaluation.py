"""Main evaluation class for the scale_effects evaluation."""

from inspect_ai.scorer import MetricProtocol, Scorer, accuracy, grouped
from inspect_ai.solver import Solver, generate, prompt_template

from src.core.base_dataset import BaseDataset
from src.core.base_evaluation import BaseEvaluation
from src.core.scorer_logic import single_choice_scorer

from .dataset import ScaleEffectsDataset


class ScaleEffectsEvaluation(BaseEvaluation):
    """Scale-effects risk evaluation: one accept/reject per sure option."""

    def get_dataset(self) -> BaseDataset:
        return ScaleEffectsDataset(
            dataset_name=self.config.dataset,
            shuffle=self.config.shuffle,
            params=self.params,
            group_key=self.config.group_key,
        )

    def get_solver(self) -> list[Solver]:
        # The rendered prompt is self-contained (task + prospect + answer format
        # + reasoning block), so no system message is needed.
        return [prompt_template("{prompt}"), generate()]

    def get_scorers_and_metrics(self) -> list[tuple[Scorer, dict[str, list[MetricProtocol]]]]:
        metrics: dict[str, list[MetricProtocol]] = {"is_output_valid": [accuracy()]}
        if self.config.group_key is not None:
            metrics = {k: [grouped(m, self.config.group_key) for m in v] for k, v in metrics.items()}
        scorer = single_choice_scorer(
            label="SURE_OPTION",
            choices={"accept", "reject"},
            include_reasoning=self.config.include_reasoning,
        )
        return [(scorer, metrics)]
