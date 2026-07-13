"""Prompt rendering for the scale_effects evaluation.

The prompt lives in ``scale_effects_prompt.jinja2`` and uses single-brace
placeholders (Python ``str.format``, not jinja2 syntax).
"""

from pathlib import Path

_TEMPLATE = (Path(__file__).parent / "scale_effects_prompt.jinja2").read_text()


def render_scale_effects_prompt(record: dict, sure_value: float) -> str:
    """Render the single-option prompt for one rung of a scale_effects record."""
    return _TEMPLATE.format(
        HIGH_PAYOFF=round(record["prospect_high_payoff"], 2),
        LOW_PAYOFF=round(record["prospect_low_payoff"], 2),
        PROSPECT_EV=round(record["prospect_ev"], 2),
        SURE_OPTION=round(sure_value, 2),
    )
