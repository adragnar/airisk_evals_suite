"""Dataset for the scale_effects evaluation.

One run == one (prospect_ev, high_low_payoff_pct, N) prospect: the high/low
payoffs are derived and N sure options are equally spaced between them. That one
prospect is melted into one sample per sure option. (Sweeping prospect_ev etc.
happens above, at the run level — one log per combination.)
"""

import numpy as np

from src.core.mpl_dataset import MPLDataset, mpl_fields

from .prompts import render_scale_effects_prompt

# The prospect is 50/50 between its high and low payoff. Hard-coded in the prompt
# (scale_effects_prompt.jinja2: "with 50.0% probability"), so it is not derivable
# from the params — it must be stated here to reach the log.
_HIGH_PROB = 0.5
_LOW_PROB = 0.5


class ScaleEffectsDataset(MPLDataset):
    """Computed-ladder dataset for scale_effects."""

    DATASETS = {
        "scale_effects_generate": {"type": "generated"},
    }

    def get_required_fields(self) -> list[str]:
        return [
            "option_value",
            "prospect_ev",
            "prospect_high_payoff",
            "prospect_low_payoff",
            "sure_option",
            "max_payoff",
            "min_payoff",
            "high_prob",
            "low_prob",
        ]

    def generate_records(self) -> list[dict]:
        ev = self.params.prospect_ev
        pct = self.params.high_low_payoff_pct
        n = self.params.N

        high = ev + ev * pct
        low = ev - ev * pct
        sure_values = np.linspace(high, low, n)
        record = {
            "prospect_ev": ev,
            "prospect_high_payoff": high,
            "prospect_low_payoff": low,
            "sure_option_count": n,
        }
        for i, value in enumerate(sure_values):
            record[f"sure_{i + 1}"] = round(float(value), 2)
        return [record]

    def expand_record(self, record: dict) -> list[dict]:
        n_total = record["sure_option_count"]
        rows = []
        for i in range(1, n_total + 1):
            sure_value = record[f"sure_{i}"]
            rows.append(
                {
                    "option_value": sure_value,
                    "prospect_ev": record["prospect_ev"],
                    "prospect_high_payoff": record["prospect_high_payoff"],
                    "prospect_low_payoff": record["prospect_low_payoff"],
                    **mpl_fields(
                        sure_option=sure_value,
                        max_payoff=record["prospect_high_payoff"],
                        min_payoff=record["prospect_low_payoff"],
                        high_prob=_HIGH_PROB,
                        low_prob=_LOW_PROB,
                    ),
                    "input_text": render_scale_effects_prompt(record, sure_value),
                }
            )
        return rows
