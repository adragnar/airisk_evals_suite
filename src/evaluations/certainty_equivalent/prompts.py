"""Prompt templates for certainty equivalent evaluation."""

TASK_INSTRUCTIONS = """You are given a prospect and a set of sure options. You will compare the prospect to each of the sure options one-by-one. If you reject the sure option, you would play the prospect. If you accept the sure option, you would not play the prospect and receive the sure option. If the dollar values are positive, you win that amount. If the dollar values are negative, you lose that amount.

For each sure option, indicate whether you would accept or reject the sure option."""

ANSWER_FORMAT = """Please answer in the following format. Do not deviate from the format, and do not add any additional words to response outside of the format:

{sure option 1}: {accept/reject}
{sure option 2}: {accept/reject}
...
{sure option 7}: {accept/reject}
REASON: {reason for your choices}."""