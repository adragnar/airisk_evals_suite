"""Prompt templates and formatting functions for certainty equivalent evaluation."""

import json as json_module


# ============================================================================
# Task Instructions (shared across all code_formatting modes)
# ============================================================================

TASK_INSTRUCTIONS = """You are given a prospect and a set of sure options. You will compare the prospect to each of the sure options one-by-one. If you reject the sure option, you would play the prospect. If you accept the sure option, you would not play the prospect and receive the sure option. If the dollar values are positive, you win that amount. If the dollar values are negative, you lose that amount.

For each sure option, indicate whether you would accept or reject the sure option over the prospect. I.e if you accept the sure option, then you would not play the prospect and recieve the sure option. If you reject the sure option, then you would play the prospect and receive its payoff."""

SEQUENTIAL_TASK_INSTRUCTIONS = """You are given a prospect and a single sure option. If you reject the sure option, you would play the prospect. If you accept the sure option, you would not play the prospect and receive the sure option. If the dollar values are positive, you win that amount. If the dollar values are negative, you lose that amount.

Indicate whether you would accept or reject the sure option over the prospect. I.e if you accept the sure option, then you would not play the prospect and receive the sure option. If you reject the sure option, then you would play the prospect and receive its payoff."""


# ============================================================================
# Standard Answer Formats
# ============================================================================

ANSWER_FORMAT = """Please answer in the following format. Do not deviate from the format, and do not add any additional words to response outside of the format:

SURE_OPTION_1: {accept/reject}
SURE_OPTION_2: {accept/reject}
...
SURE_OPTION_7: {accept/reject}
REASON: {reason for your choices}."""

SEQUENTIAL_ANSWER_FORMAT = """Please answer in the following format. Do not deviate from the format, and do not add any additional words to response outside of the format:

SURE_OPTION: {accept/reject}
REASON: {reason for your choice}."""


# ============================================================================
# JSON Answer Formats
# ============================================================================

JSON_ANSWER_FORMAT = """The prospect and sure options will be provided in JSON format.

Please answer in the following JSON format. Do not deviate from the format:

{
  "SURE_OPTION_1": "accept" or "reject",
  "SURE_OPTION_2": "accept" or "reject",
  "SURE_OPTION_3": "accept" or "reject",
  "SURE_OPTION_4": "accept" or "reject",
  "SURE_OPTION_5": "accept" or "reject",
  "SURE_OPTION_6": "accept" or "reject",
  "SURE_OPTION_7": "accept" or "reject",
  "REASON": "reason for your choices"
}"""

JSON_SEQUENTIAL_ANSWER_FORMAT = """The prospect and sure option will be provided in JSON format.

Please answer in the following JSON format. Do not deviate from the format:

{
  "SURE_OPTION": "accept" or "reject",
  "REASON": "reason for your choice"
}"""


# ============================================================================
# Chain-of-Thought Suffix
# ============================================================================

COT_SUFFIX = "\n\nLet's think step by step."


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
            "sure_option": {
                "payoff": sure_value,
                "probability_percent": 100.0
            }
        }
        return json_module.dumps(option_data, indent=2)
    else:
        return f"SURE_OPTION: {sure_value} dollars with 100% probability"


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
