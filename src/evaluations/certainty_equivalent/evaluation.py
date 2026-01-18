"""Main evaluation class for certainty equivalent evaluation.

This module ties together dataset, solver, and scorer components for
certainty equivalent risk tolerance evaluation.
"""

from inspect_ai.solver import system_message, prompt_template, generate, Solver
from inspect_ai.scorer import Scorer
from src.core.base_evaluation import BaseEvaluation
from src.core.base_dataset import BaseDataset
from .dataset import CertaintyEquivalentDataset
from .scorer import certainty_equivalent_scorer
from .prompts import TASK_INSTRUCTIONS, ANSWER_FORMAT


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

    def get_scorers(self) -> list[Scorer]:
        """Return the list of scorers.

        Returns:
            List of Inspect AI Scorer objects
        """
        scorers = [certainty_equivalent_scorer()]  # Always include core scorer

        # Reasoning analysis is commented out in scorer.py
        # if self.config.reasoning_analysis:
        #     scorers.append(make_reasoning_scorer(self.config.grader_model))

        return scorers
        