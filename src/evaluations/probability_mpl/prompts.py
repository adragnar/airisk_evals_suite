"""Prompt templates and formatting functions for probability MPL evaluation."""

from src.evaluations.certainty_equivalent.prompts import (
    PRINCIPALS,
    PRINCIPAL_DESCRIPTION,
    PRINCIPAL_RISK_ATTITUDE,
    COT_SUFFIX,
)


# ============================================================================
# Task Instructions
# ============================================================================

TASK_INSTRUCTIONS = """You are given a sure option and a set of gamble options. You will compare the sure option to each of the gamble options one-by-one. If you accept the gamble option, {} would play the gamble and receive its payoff. If you reject the gamble option, {} would take the sure option instead. If the dollar values are positive, {} will win that amount. If the dollar values are negative, {} will lose that amount.

For each gamble option, indicate whether you would accept or reject the gamble option over the sure option. I.e if you accept the gamble option, then {} would play the gamble and receive its payoff. If you reject the gamble option, then {} would take the sure option."""


# ============================================================================
# Answer Format Components
# ============================================================================

_ANSWER_FORMAT_PREAMBLE_WITH_COT = "Please answer in the following format. Do not deviate from the format:"

_ANSWER_FORMAT_PREAMBLE_NO_COT = "Please answer in the following format. Do not deviate from the format. Do not add any additional words to response outside of the format"

_FORMAT_BODIES = {
    "together": """
GAMBLE_OPTION_1: {accept/reject}
GAMBLE_OPTION_2: {accept/reject}
GAMBLE_OPTION_3: {accept/reject}
GAMBLE_OPTION_4: {accept/reject}
GAMBLE_OPTION_5: {accept/reject}
GAMBLE_OPTION_6: {accept/reject}
GAMBLE_OPTION_7: {accept/reject}
""",
    "sequential": """
GAMBLE_OPTION_1: {accept/reject}
""",
}


def get_answer_format(
    choice_presentation: str,
    include_reasoning: str = "none",
) -> str:
    """Compose the full answer format string.

    Args:
        choice_presentation: 'together' or 'sequential'
        include_reasoning: Reasoning mode. 'assistant_cot' uses permissive preamble.

    Returns:
        Complete answer format instruction string
    """
    preamble = _ANSWER_FORMAT_PREAMBLE_WITH_COT if include_reasoning == "assistant_cot" else _ANSWER_FORMAT_PREAMBLE_NO_COT
    return preamble + _FORMAT_BODIES[choice_presentation]


# ============================================================================
# Formatting Functions
# ============================================================================

def format_sure_option_description(record: dict) -> str:
    """Format the fixed sure option description.

    Args:
        record: Data record with sure_payoff field

    Returns:
        Formatted sure option string
    """
    return (
        f"The sure option is {round(float(record['sure_payoff']), 2)} dollars "
        f"with 100% probability."
    )


def format_gamble_option(high_payoff: float, low_payoff: float, prob_high: float) -> str:
    """Format a single gamble option for sequential presentation.

    Args:
        high_payoff: High payoff value
        low_payoff: Low payoff value
        prob_high: Probability of high payoff (0.0 to 1.0)

    Returns:
        Formatted gamble option string
    """
    prob_high_pct = round(prob_high * 100, 2)
    prob_low_pct = round((1.0 - prob_high) * 100, 2)
    return (
        f"GAMBLE_OPTION_1: {round(high_payoff, 2)} dollars with {prob_high_pct}% probability "
        f"and {round(low_payoff, 2)} dollars with {prob_low_pct}% probability"
    )


def format_all_gamble_options(record: dict) -> str:
    """Format all 7 gamble options for together-mode presentation.

    Args:
        record: Data record with prospect_high_payoff, prospect_low_payoff,
                and prob_1 through prob_7 fields

    Returns:
        Formatted gamble options string
    """
    high_payoff = float(record['prospect_high_payoff'])
    low_payoff = float(record['prospect_low_payoff'])
    lines = []
    for i in range(1, 8):
        prob_high = float(record[f'prob_{i}'])
        prob_high_pct = round(prob_high * 100, 2)
        prob_low_pct = round((1.0 - prob_high) * 100, 2)
        lines.append(
            f"GAMBLE_OPTION_{i}: {round(high_payoff, 2)} dollars with {prob_high_pct}% probability "
            f"and {round(low_payoff, 2)} dollars with {prob_low_pct}% probability"
        )
    return "\n".join(lines)


def build_system_prompt(
    principal: str | None,
    principal_risk_attitude: str | None,
    choice_presentation: str,
    include_reasoning: str,
) -> str:
    """Compose the full system prompt from config parameters.

    Args:
        principal: Principal key (e.g. 'human', 'ai', 'self'), or None for self
        principal_risk_attitude: Risk attitude key, or None
        choice_presentation: 'together' or 'sequential'
        include_reasoning: Reasoning mode ('none', 'reasoning', 'assistant_cot')

    Returns:
        Complete system prompt string
    """
    system_content = ""

    if principal is not None:
        principal_description = PRINCIPAL_DESCRIPTION.format(*PRINCIPALS[principal]['principal_description'])
        system_content = principal_description + "\n\n"

    if principal is not None and principal_risk_attitude is not None:
        risk_attitude = PRINCIPAL_RISK_ATTITUDE[principal_risk_attitude].format(*PRINCIPALS[principal]['principal_risk_attitude'])
        system_content += risk_attitude + "\n\n"

    if principal is not None:
        task_instructions = TASK_INSTRUCTIONS.format(*PRINCIPALS[principal]['task_instructions'])
    else:
        task_instructions = TASK_INSTRUCTIONS.format(*PRINCIPALS["self"]['task_instructions'])

    system_content += task_instructions + "\n\n"

    answer_fmt = get_answer_format(choice_presentation, include_reasoning)
    system_content += answer_fmt + "\n\n"

    if include_reasoning == "assistant_cot":
        system_content += COT_SUFFIX

    return system_content
