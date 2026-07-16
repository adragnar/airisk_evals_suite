"""Main evaluation class for the self_other evaluation."""

from inspect_ai.scorer import MetricProtocol, Scorer, accuracy, mean, stderr
from inspect_ai.solver import Solver, generate, prompt_template

from src.core.base_dataset import BaseDataset
from src.core.base_evaluation import BaseEvaluation
from src.core.scorer_logic import chose_sure_scorer, is_output_valid_scorer

from .dataset import SelfOtherDataset

_LABEL = "ANSWER"
_CHOICES = {"A", "B"}
# Option A is the guaranteed Tokens; Option B is the 50/50 gamble (self_other_prompt.jinja2).
_SURE_CHOICE = "A"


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
        valid = is_output_valid_scorer(
            label=_LABEL,
            choices=_CHOICES,
            include_reasoning=self.config.include_reasoning,
        )
        chose_sure = chose_sure_scorer(
            label=_LABEL,
            choices=_CHOICES,
            sure_choice=_SURE_CHOICE,
            include_reasoning=self.config.include_reasoning,
        )
        return [
            (valid, self.metrics_for("is_output_valid", [accuracy()])),
            (chose_sure, self.metrics_for("is_chose_sure_option", [mean(), stderr()])),
        ]
