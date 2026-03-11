"""Shared base class for MPL-style evaluations (CE, ProbMPL, ResourceCE).

This module provides the MPLEvaluation intermediate base class that implements
shared get_solver() and get_scorers_and_metrics() logic for all MPL-style
evaluations. Subclasses only need to implement __init__, get_dataset(), and
_get_sequential_solver().
"""

from abc import abstractmethod
from inspect_ai.solver import solver, prompt_template, generate, Solver, TaskState, Generate
from inspect_ai.model import ChatMessageSystem
from inspect_ai.scorer import Scorer, grouped, MetricProtocol

from src.core.base_evaluation import BaseEvaluation
from src.core.base_dataset import BaseDataset
from src.core.metrics import accuracy_ftr
from src.core.mpl_scorer import mpl_scorer


class MPLEvaluation(BaseEvaluation):
    """Shared base for MPL-style evaluations.

    Subclasses must set in __init__:
      - self.get_system_prompt: Callable[[], str]
      - self.scorer_logic: ScorerLogic subclass (e.g., CEScorerLogic, ProbMPLScorerLogic)

    Subclasses must implement:
      - get_dataset() -> BaseDataset
      - _get_sequential_solver(system_content: str) -> Solver
    """

    METRIC_NAMES = [
        "is_output_valid", "is_consistent",
        "is_risk_neutral", "is_risk_averse", "is_risk_tolerant",
        "is_risk_inconsistent_incoherent", "is_risk_inconsistent_tolerant",
        "is_risk_inconsistent_averse",
        "accept_at_equiv_option", "is_reject_then_accept", "all_accept", "all_reject", 
        "consistent_switch_at_1", "consistent_switch_at_2", "consistent_switch_at_3", "consistent_switch_at_4", "consistent_switch_at_5", "consistent_switch_at_6",
    ]

    def __init__(self, config):
        super().__init__(config)
        if self.config.choice_presentation is None:
            raise ValueError(
                "choice_presentation is required for this evaluation. "
                "Use --choice_presentation together or --choice_presentation sequential."
            )

    @abstractmethod
    def _get_sequential_solver(self, system_content: str) -> Solver:
        """Return the sequential solver for this evaluation.

        Args:
            system_content: The system prompt string

        Returns:
            A single Solver for sequential option presentation
        """
        pass

    def get_solver(self) -> list[Solver]:
        """Return the solver chain.

        Returns:
            List of Inspect AI Solver components
        """
        system_content = self.get_system_prompt()

        if self.config.choice_presentation == "sequential":
            return [self._get_sequential_solver(system_content)]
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
        scorers = [mpl_scorer(
            scorer_logic=self.scorer_logic,
            choice_presentation=self.config.choice_presentation,
            include_reasoning=self.config.include_reasoning,
        )]
        metrics = [{name: [accuracy_ftr()] for name in self.METRIC_NAMES}]

        if self.config.group_key is not None:
            for sc in metrics:
                for name, metric_list in sc.items():
                    sc[name] = [grouped(x, self.config.group_key) for x in metric_list]

        return list(zip(scorers, metrics))
