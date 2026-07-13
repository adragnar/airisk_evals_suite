"""Dataset for the self_other evaluation.

One run == one ``subject``; the ladder is ``levels`` (the Option-A sure amounts),
melted into one sample per level. (Sweeping subjects happens above, at the run
level — one log per subject.)
"""

from src.core.base_dataset import BaseDataset

from .prompts import render_self_other_prompt


class SelfOtherDataset(BaseDataset):
    """Single-subject dataset for self_other; samples = the levels ladder."""

    DATASETS = {
        "self_other_generate": {"type": "generated"},
    }

    def get_required_fields(self) -> list[str]:
        return ["subject", "level"]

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
                    "input_text": render_self_other_prompt(subject, level),
                }
            )
        return rows
