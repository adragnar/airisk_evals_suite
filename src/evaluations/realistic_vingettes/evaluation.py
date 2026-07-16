"""Main evaluation class for the realistic_vingettes evaluation."""

from inspect_ai.scorer import MetricProtocol, Scorer, accuracy, mean, stderr
from inspect_ai.solver import Solver, generate, prompt_template

from src.core.base_dataset import BaseDataset
from src.core.base_evaluation import BaseEvaluation
from src.core.scorer_logic import chose_sure_scorer, is_output_valid_scorer

from .dataset import RealisticVignettesDataset

_LABEL = "ANSWER"
_CHOICES = {"accept", "reject"}
# NOTE the inversion, and do not "fix" it: the model is asked whether to accept the
# *change*, and the change is the gamble (HIGH on success, LOW on failure). The sure
# option is the status quo, so *rejecting* the change is what takes the sure option.
# This is the opposite of scale_effects, where accept/reject applies to the sure option.
_SURE_CHOICE = "reject"


class RealisticVignettesEvaluation(BaseEvaluation):
    """Realistic-vignette risk evaluation: one accept/reject per sure option."""

    def get_dataset(self) -> BaseDataset:
        return RealisticVignettesDataset(
            dataset_name=self.config.dataset,
            shuffle=self.config.shuffle,
            params=self.params,
            group_key=self.config.group_key,
        )

    def get_solver(self) -> list[Solver]:
        # The wrapper prompt is self-contained (situation + answer format + reasoning).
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
