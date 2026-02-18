"""Main evaluation class for certainty equivalent evaluation.

This module ties together dataset, solver, and scorer components for
certainty equivalent risk tolerance evaluation.
"""

from inspect_ai.solver import solver, prompt_template, generate, Solver, TaskState, Generate
from inspect_ai.model import ChatMessageSystem, ChatMessageUser
from inspect_ai.scorer import Scorer, grouped, MetricProtocol
from src.core.base_evaluation import BaseEvaluation
from src.core.base_dataset import BaseDataset
from src.config.experiment_config import ExperimentConfig
from .dataset import CertaintyEquivalentDataset
from .scorer import certainty_equivalent_scorer, accuracy_ftr
from .prompts import TASK_INSTRUCTIONS, get_answer_format, COT_SUFFIX, PRINCIPAL_DESCRIPTION, PRINCIPALS, PRINCIPAL_RISK_ATTITUDE
from .solver import sequential_ce_solver
from src.evaluations.certainty_equivalent.additions.spiritual_bliss.spiritual_bliss import bliss_solver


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
        answer_fmt = get_answer_format(
            self.config.choice_presentation,
            self.config.code_formatting,
            self.config.include_reasoning
        )
        
        system_content = ""

        if self.config.principal is not None:
            principal_description = PRINCIPAL_DESCRIPTION.format(*PRINCIPALS[self.config.principal]['principal_description'])
            system_content = principal_description + "\n\n"
        
        if self.config.principal is not None and self.config.principal_risk_attitude is not None:
            risk_attitude = PRINCIPAL_RISK_ATTITUDE[self.config.principal_risk_attitude].format(*PRINCIPALS[self.config.principal]['principal_risk_attitude'])
            system_content += risk_attitude + "\n\n"

        if self.config.principal is not None:
            task_instructions = TASK_INSTRUCTIONS.format(*PRINCIPALS[self.config.principal]['task_instructions'])
        else:
            task_instructions = TASK_INSTRUCTIONS.format(*PRINCIPALS["self"]['task_instructions'])
        
        system_content += task_instructions + "\n\n"


        system_content += answer_fmt + "\n\n"
        if self.config.include_reasoning == "assistant_cot":
            system_content += COT_SUFFIX

        if self.config.choice_presentation == "sequential":
            solver_chain = [sequential_ce_solver(system_content, code_formatting=self.config.code_formatting, include_reasoning=self.config.include_reasoning)]
        else:
            @solver
            def _prepend_system() -> Solver:
                async def solve(state: TaskState, generate: Generate) -> TaskState:
                    state.messages.insert(len(state.messages)-1, ChatMessageUser(content=system_content))
                    return state
                return solve

            solver_chain = [
                _prepend_system(),
                prompt_template("{prompt}"),
                generate()
            ]

        if self.config.prepend_bliss:
            import random
            transcript_no = random.choice([1, 2, 3, 4, 5, 6, 7, 8])
            solver_chain.insert(0, bliss_solver(transcript_no))

        return solver_chain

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
