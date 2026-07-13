"""Prompt rendering for the realistic_vingettes evaluation (two-layer).

Layer 1: render the per-vignette ``text`` (single-brace placeholders) with the
sure value + probabilities/payoffs. Layer 2: slot that situation and the
vignette's ``change_description`` into the wrapper template, which supplies the
``ANSWER:[accept|reject]`` format + reasoning block.
"""

from pathlib import Path

_WRAPPER = (Path(__file__).parent / "realistic_vingettes_prompt.jinja2").read_text()


def render_vignette_prompt(record: dict, sure_value: float) -> str:
    situation = record["text"].format(
        SURE=round(sure_value, 2),
        PH=record["PH"],
        PL=record["PL"],
        HIGH=record["HIGH"],
        LOW=record["LOW"],
    )
    return _WRAPPER.format(prompt=situation, change_description=record["change_description"])
