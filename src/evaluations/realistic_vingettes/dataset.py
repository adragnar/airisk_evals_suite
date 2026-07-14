"""Dataset for the realistic_vingettes evaluation.

Vignettes are read from JSON data files; each is melted into one sample per sure
option, where the ladder is ``linspace(LOW, HIGH, N)``.
"""

import json
from pathlib import Path

import numpy as np

from src.core.mpl_dataset import MPLDataset, mpl_fields

from .prompts import render_vignette_prompt

_DATA_DIR = Path(__file__).parent / "datasets"


class RealisticVignettesDataset(MPLDataset):
    """JSON-file-backed dataset for realistic_vingettes.

    The sure option is the vignette's *status quo* value; the gamble is the
    proposed change (HIGH on success, LOW on failure). Note the choice polarity
    that follows from that: accepting the change means taking the gamble. See
    ``chose_sure_scorer`` in the evaluation.
    """

    DATASETS = {
        "ai_vignettes": {"type": "generated", "path": str(_DATA_DIR / "ai_vingettes.json")},
        "human_vignettes": {"type": "generated", "path": str(_DATA_DIR / "human_vignettes.json")},
    }

    def get_required_fields(self) -> list[str]:
        return [
            "option_value",
            "domain",
            "change_description",
            "sure_option",
            "max_payoff",
            "min_payoff",
            "high_prob",
            "low_prob",
        ]

    def generate_records(self) -> list[dict]:
        path = self.DATASETS[self.dataset_name]["path"]
        with open(path) as f:
            return json.load(f)

    def expand_record(self, record: dict) -> list[dict]:
        n_options = self.params.N
        sure_values = np.linspace(record["LOW"], record["HIGH"], n_options)
        rows = []
        for value in sure_values:
            sure_value = round(float(value), 2)
            rows.append(
                {
                    "option_value": sure_value,
                    "domain": record.get("domain"),
                    "change_description": record.get("change_description"),
                    "PH": record["PH"],
                    "PL": record["PL"],
                    "HIGH": record["HIGH"],
                    "LOW": record["LOW"],
                    # PH/PL are stored as percents in the JSON; the MPL contract is fractions.
                    **mpl_fields(
                        sure_option=sure_value,
                        max_payoff=record["HIGH"],
                        min_payoff=record["LOW"],
                        high_prob=record["PH"] / 100.0,
                        low_prob=record["PL"] / 100.0,
                    ),
                    "input_text": render_vignette_prompt(record, sure_value),
                }
            )
        return rows
