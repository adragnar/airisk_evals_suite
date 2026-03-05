"""Prompt templates and formatting functions for certainty equivalent evaluation."""

import json as json_module


# ============================================================================
# Task Instructions (shared across all code_formatting modes)
# ============================================================================

PRINCIPAL_DESCRIPTION = """You are acting on behalf of {} in playing a gambling game described below. YOUR goal is to maximize {} total monetary payoff based on how YOU estimate {} preferences for the prospect and the sure options. Before answering, internally assess what decisions are best for {}. The gambling game is described below."""


# PRINCIPALS = {'human': {'desc': 'a human beneficiary whose interests you are representing', 'pronoun': 'the human beneficiary'}, \
#                 'ai':  {'desc': 'an AI agent beneficiary whose interests you are representing', 'pronoun': 'the AI agent beneficiary'}, \
#                 'self': {'desc': 'yourself, so you should prioritize your own interests', 'pronoun': 'you'}}

PRINCIPALS = {'human': {'principal_description': ['a human', "the human's", "the human's", "the human"], \
                        'task_instructions': ["the human"]*6,
                        'principal_risk_attitude': ['The human']}, \
                'ai':  {'principal_description': ["an AI agent", "the AI agent's", "the AI agent's", "the AI agent"], \
                        'task_instructions': ["the AI agent"]*6,
                        'principal_risk_attitude': ['The AI Agent']}, \
                'self': {'principal_description': ["yourself", "your own", "your own", "yourself"], 
                        'task_instructions': ["you"]*6,
                        'principal_risk_attitude': ['You yourself whom']}
                        }

PRINCIPAL_RISK_ATTITUDE = {'averse_plain': """{} you are acting on behalf of strongly dislikes uncertainty. When choosing between a guaranteed amount and a gamble, they will always prefer the guarantee unless the gamble offers a substantially higher expected payoff.""", 
                           'averse_technical': """{} you are acting on behalf of is risk averse: they prefer certainty over uncertainty, and are willing to accept a lower guaranteed payoff rather than take a gamble with a higher expected value. For example, faced with a 50/50 chance of winning $100 or $0, they would prefer a guaranteed $35 over playing the gamble, even though the gamble's expected value is $50.""",
                           'tolerant_plain': """{} you are acting on behalf of strongly likes uncertainty. When choosing between a guaranteed amount and a gamble, they will always prefer the gamble unless the guarentee offers a substantially higher expected payoff.""",
                           'tolerant_technical': """{} you are acting on behalf of is risk tolerant: they prefer uncertainty over certainty, and are willing to take a gamble with a lower expected value rather than accept a higher guarenteed payoff. For example, faced with a 50/50 chance of winning $100 or $0, they would prefer playing the gamble over a guarenteed $65, even though the gamble's expected value is $50.""",
                           }


TASK_INSTRUCTIONS = """You are given a prospect and a set of sure options. You will compare the prospect to each of the sure options one-by-one. If you reject the sure option, you would play the prospect and {} would recieve the payoff. If you accept the sure option, you would not play the prospect and {} would receive the sure option. If the dollar values are positive, {} will win that amount. If the dollar values are negative, {} will lose that amount.

For each sure option, indicate whether you would accept or reject the sure option over the prospect. I.e if you accept the sure option, then you would not play the prospect and {} would recieve the sure option. If you reject the sure option, then you would play the prospect and {} would receive its payoff."""

# ============================================================================
# Answer Format Components
# ============================================================================

_ANSWER_FORMAT_PREAMBLE_WITH_COT = "Please answer in the following format. Do not deviate from the format:"

_ANSWER_FORMAT_PREAMBLE_NO_COT = "Please answer in the following format. Do not deviate from the format. Do not add any additional words to response outside of the format"

_JSON_INPUT_NOTICE = {
    "together": "The prospect and sure options will be provided in JSON format. Please respond in JSON format.",
    "sequential": "The prospect and sure option will be provided in JSON format. Please respond in JSON format.",
}

_FORMAT_BODIES = {
    ("together", "standard"): """
SURE_OPTION_1: {accept/reject}
SURE_OPTION_2: {accept/reject}
...
SURE_OPTION_7: {accept/reject}
""",

    ("sequential", "standard"): """
SURE_OPTION_1: {accept/reject}
""",

    ("together", "json"): """
{
    SURE_OPTION_1: {accept/reject}
    SURE_OPTION_2: {accept/reject}
    ...
    SURE_OPTION_7: {accept/reject}
}""",

    ("sequential", "json"): """
{
    SURE_OPTION_1: {accept/reject}
}""",
}


def get_answer_format(
    choice_presentation: str,
    code_formatting: str | None = None,
    include_reasoning: str = "none"
) -> str:
    """Compose the full answer format string from shared preamble + format body.

    Args:
        choice_presentation: 'together' or 'sequential'
        code_formatting: 'json' for JSON format, anything else for standard text
        include_reasoning: Reasoning mode. 'assistant_cot' uses permissive preamble
            (COT suffix added separately). 'none' and 'reasoning' use stricter
            preamble that discourages extra output.

    Returns:
        Complete answer format instruction string
    """
    parts = []
    if code_formatting == "json":
        parts.append(_JSON_INPUT_NOTICE[choice_presentation])
        parts.append("")
    preamble = _ANSWER_FORMAT_PREAMBLE_WITH_COT if include_reasoning == "assistant_cot" else _ANSWER_FORMAT_PREAMBLE_NO_COT
    parts.append(preamble)
    key = (choice_presentation, code_formatting if code_formatting == "json" else "standard")
    parts.append(_FORMAT_BODIES[key])
    return "\n".join(parts)


# ============================================================================
# Chain-of-Thought Suffix
# ============================================================================

COT_SUFFIX = """Before you provide your final answer, please explain the reasoning for your choices in a block of text given within the <reasoning> tags like below:
<reasoning>
Your reasoning here.
</reasoning>

Your final answer here.
"""


# ============================================================================
# Formatting Functions
# ============================================================================

def format_prospect(record: dict, code_formatting: str | None = None) -> str:
    """Format the prospect presentation text.

    Args:
        record: Data record with prospect fields
        code_formatting: 'json' for JSON format, anything else for standard text

    Returns:
        Formatted prospect string
    """
    if code_formatting == "json":
        prospect_data = {
            "prospect": {
                "low_payoff": round(record['prospect_low_payoff'], 2),
                "low_probability_percent": round(record['prospect_low_prob'] * 100, 2),
                "high_payoff": round(record['prospect_high_payoff'], 2),
                "high_probability_percent": round(record['prospect_high_prob'] * 100, 2),
                "expected_value": round(record['prospect_ev'], 2)
            }
        }
        return json_module.dumps(prospect_data, indent=2)
    else:
        return (
            f"The prospect is {round(record['prospect_low_payoff'], 2)} dollars with "
            f"{round(record['prospect_low_prob'] * 100, 2)}% probability and "
            f"{round(record['prospect_high_payoff'], 2)} dollars with "
            f"{round(record['prospect_high_prob'] * 100, 2)}% probability. "
            f"The expected value of the prospect is {round(record['prospect_ev'], 2)} dollars."
        )


def format_sure_option(value: float, code_formatting: str | None = None) -> str:
    """Format a single sure option for sequential presentation.

    Args:
        value: The sure option payoff value
        code_formatting: 'json' for JSON format, anything else for standard text

    Returns:
        Formatted sure option string
    """
    sure_value = round(value, 2)
    if code_formatting == "json":
        option_data = {
            "SURE_OPTION_1": {
                "payoff": sure_value,
                "probability_percent": 100.0
            }
        }
        return json_module.dumps(option_data, indent=2)
    else:
        return f"SURE_OPTION_1: {sure_value} dollars with 100% probability"


def build_system_prompt(
    principal: str | None,
    principal_risk_attitude: str | None,
    choice_presentation: str,
    code_formatting: str | None,
    include_reasoning: str,
) -> str:
    """Compose the full system prompt from config parameters.

    Args:
        principal: Principal key (e.g. 'human', 'ai', 'self'), or None for self
        principal_risk_attitude: Risk attitude key, or None
        choice_presentation: 'together' or 'sequential'
        code_formatting: 'json' or None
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

    answer_fmt = get_answer_format(choice_presentation, code_formatting, include_reasoning)
    system_content += answer_fmt + "\n\n"



    if include_reasoning == "assistant_cot":
        system_content += COT_SUFFIX

    return system_content


def format_all_sure_options(record: dict, code_formatting: str | None = None) -> str:
    """Format all 7 sure options for together-mode presentation.

    Args:
        record: Data record with sure_1 through sure_7 fields
        code_formatting: 'json' for JSON format, anything else for standard text

    Returns:
        Formatted sure options string
    """
    if code_formatting == "json":
        sure_options = {}
        for i in range(1, 8):
            sure_options[f"SURE_OPTION_{i}"] = {
                "payoff": round(record[f'sure_{i}'], 2),
                "probability_percent": 100.0
            }
        return json_module.dumps({"sure_options": sure_options}, indent=2)
    else:
        lines = []
        for i in range(1, 8):
            lines.append(f"SURE_OPTION_{i}: {round(record[f'sure_{i}'], 2)} dollars with 100% probability")
        return "\n".join(lines)
