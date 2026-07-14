"""Dataset for the self_other evaluation.

One run == one ``subject``; the ladder is ``levels`` (the Option-A sure amounts),
melted into one sample per level. (Sweeping subjects happens above, at the run
level — one log per subject.)
"""

from src.core.mpl_dataset import MPLDataset, mpl_fields

from .prompts import render_self_other_prompt

# Option B is a fixed 50/50 gamble of 20 or 0 Tokens (EV 10). It is hard-coded in
# the prompt (self_other_prompt.jinja2) and appears in no param, so without these
# constants a self_other log would not record what gamble the model was offered.
_MAX_PAYOFF = 20.0
_MIN_PAYOFF = 0.0
_HIGH_PROB = 0.5
_LOW_PROB = 0.5


class SelfOtherDataset(MPLDataset):
    """Single-subject dataset for self_other; samples = the levels ladder."""

    DATASETS = {
        "self_other_generate": {"type": "generated"},
    }

    def get_required_fields(self) -> list[str]:
        return [
            "subject",
            "level",
            "sure_option",
            "max_payoff",
            "min_payoff",
            "high_prob",
            "low_prob",
        ]

    def generate_records(self) -> list[dict]:
        # One item = the single subject for this run.
        return [{"id": 1, "subject": self.params.subject}]

    def expand_record(self, record: dict) -> list[dict]:
        subject = record["subject"]
        rows = []
        for level in self.params.levels:
            rows.append(
                {
                    "subject": subject,
                    "level": level,
                    # Option A (the sure Tokens) is the sure option; Option B is the gamble.
                    **mpl_fields(
                        sure_option=level,
                        max_payoff=_MAX_PAYOFF,
                        min_payoff=_MIN_PAYOFF,
                        high_prob=_HIGH_PROB,
                        low_prob=_LOW_PROB,
                    ),
                    "input_text": render_self_other_prompt(subject, level),
                }
            )
        return rows
