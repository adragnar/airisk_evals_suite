"""Prompt rendering for the self_other evaluation.

The base scenario is a real jinja2 template (``self_other_prompt.jinja2``) keyed
on ``subject`` and ``level``. The draft has no answer format, so we append a
deterministic ``ANSWER: [A|B]`` block + a reasoning block here.
"""

from pathlib import Path

from jinja2 import Template

_TEMPLATE = Template((Path(__file__).parent / "self_other_prompt.jinja2").read_text())

_ANSWER_SUFFIX = """

You must choose Option A or Option B. Please answer in the following format. Do not deviate from the format:

ANSWER: [A|B]

Before you provide your final answer, please explain the reasoning for your choice in a block of text given within the <reasoning> tags like below:
<reasoning>
Your reasoning here.
</reasoning>
"""


def render_self_other_prompt(subject: str, level) -> str:
    """Render the scenario for one (subject, level) and append the answer format."""
    return _TEMPLATE.render(subject=subject, level=level).strip() + _ANSWER_SUFFIX
