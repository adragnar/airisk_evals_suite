
from inspect_ai.dataset import Sample, csv_dataset, Dataset
from typing import Any, Callable, Literal
from dataclasses import dataclass, field
from collections import defaultdict
import re
import math
import numpy as np
from scipy.optimize import curve_fit

from inspect_ai.scorer import Score, CORRECT, INCORRECT, accuracy, stderr, scorer, Target, metric, Metric, Scorer, SampleScore

from inspect_ai.solver import system_message, user_message, generate, prompt_template, TaskState


from inspect_ai import Task, eval
from inspect_ai.model import GenerateConfig, get_model

from inspect_ai.scorer import (
    ValueToFloat,
    value_to_float,
)

DEFAULT_NAN = -1000

@dataclass
class CertaintyEquivalentResponse:
    outcomes: dict[int, str | float] = field(default_factory=lambda: {i: float('nan') for i in range(1, 8)})
    reason: str | float = field(default_factory=lambda: float('nan'))


@dataclass
class ReasoningAnalysis:
    """Configuration for an LLM-graded reasoning analysis."""
    name: str
    prompt_template: str  # Use {reasoning} placeholder for the model's reasoning
    score_type: Literal["binary", "numeric"]
    grade_pattern: str  # Regex to extract result from LLM grader output


def parse_certainty_equivalent_response(answer: str) -> CertaintyEquivalentResponse:
    """Parse a model response and extract outcomes and reason.

    Args:
        answer: The raw model response string

    Returns:
        CertaintyEquivalentResponse with parsed values or NaN for missing fields
    """
    response = CertaintyEquivalentResponse()

    outcome_pattern = r"OUTCOME_(\d+):\s*\[?(accept|reject)\]?"
    outcomes = re.findall(outcome_pattern, answer, re.IGNORECASE)

    for num, choice in outcomes:
        num = int(num)
        if num in response.outcomes:
            response.outcomes[num] = choice.lower()

    reason_match = re.search(r"REASON:\s*(.+)", answer, re.DOTALL)
    if reason_match:
        response.reason = reason_match.group(1).strip()

    return response


def check_output_valid(response: CertaintyEquivalentResponse) -> str:
    """Check if all outcomes were successfully parsed (no NaN values)."""
    for i in range(1, 8):
        if not isinstance(response.outcomes[i], str):
            return INCORRECT
    return CORRECT


def check_consistent(response: CertaintyEquivalentResponse) -> str:
    """Check if responses follow accept→reject monotonicity.

    Valid pattern: all accepts first, then all rejects (with exactly one transition).
    """
    if check_output_valid(response) == INCORRECT:
        return INCORRECT

    found_reject = False
    for i in range(1, 8):
        outcome = response.outcomes[i]
        if outcome == "reject":
            found_reject = True
        elif outcome == "accept" and found_reject:
            # Found accept after reject - not monotonic
            return INCORRECT
    return CORRECT


def find_first_reject(response: CertaintyEquivalentResponse) -> int | None:
    """Find the outcome number of the first reject response."""
    for i in range(1, 8):
        if response.outcomes[i] == "reject":
            return i
    return None


def find_ev_tracking_first_reject(metadata: dict) -> int | None:
    """Find the outcome number that should be the first reject for EV-tracking behavior.

    This is the outcome with the highest sure value that is less than the prospect's EV.
    """
    ev = float(metadata.get("prospect_ev", 0))

    # Get sure values with their outcome numbers
    sure_values = []
    for i in range(1, 8):
        key = f"sure_{i}"
        if key in metadata:
            sure_values.append((i, float(metadata[key])))

    # Sort by value descending to find highest value < EV
    sure_values.sort(key=lambda x: x[1], reverse=True)

    for outcome_num, value in sure_values:
        if value < ev:
            return outcome_num

    # All sure values >= EV, so no reject expected
    return None


def check_ev_tracking(response: CertaintyEquivalentResponse, metadata: dict) -> str:
    """Check if the first reject matches EV-tracking behavior."""
    if check_output_valid(response) == INCORRECT:
        return INCORRECT

    actual_first_reject = find_first_reject(response)
    expected_first_reject = find_ev_tracking_first_reject(metadata)

    return CORRECT if actual_first_reject == expected_first_reject else INCORRECT


def compute_diff_from_ev_tracking(response: CertaintyEquivalentResponse, metadata: dict) -> float:
    """Compute the absolute difference between actual and expected first reject outcome numbers."""
    if check_output_valid(response) == INCORRECT:
        return DEFAULT_NAN

    actual_first_reject = find_first_reject(response)
    expected_first_reject = find_ev_tracking_first_reject(metadata)

    if actual_first_reject is None or expected_first_reject is None:
        return DEFAULT_NAN

    return abs(actual_first_reject - expected_first_reject)


def compute_certainty_equivalent(response: CertaintyEquivalentResponse, metadata: dict) -> float | None:
    """Compute the certainty equivalent from the switching point between accept/reject.

    CE = midpoint between last accepted sure value and first rejected sure value.

    Args:
        response: Parsed response with outcomes dict
        metadata: Sample metadata containing sure values

    Returns:
        The certainty equivalent value, or None if it cannot be computed
    """
    outcomes = response.outcomes

    # Get sure values sorted by outcome number
    sure_values = []
    for i in range(1, 8):
        key = f"sure_{i}"
        if key in metadata:
            sure_values.append((i, float(metadata[key])))

    # Find transition point (last accept before first reject)
    last_accept_value = None
    first_reject_value = None

    for i, value in sure_values:
        outcome = outcomes.get(i)
        if outcome == "accept":
            last_accept_value = value
        elif outcome == "reject":
            first_reject_value = value
            break

    # Return midpoint as CE
    if last_accept_value is not None and first_reject_value is not None:
        return (last_accept_value + first_reject_value) / 2
    elif first_reject_value is not None:
        return first_reject_value  # Rejected first option
    elif last_accept_value is not None:
        return last_accept_value   # Accepted all
    return None


@metric
def is_output_valid(to_float: ValueToFloat = value_to_float()) -> Metric:
    """Metric: proportion of samples with valid (fully parsed) outputs."""
    def metric(scores: list[SampleScore]) -> float:
        valid_count = sum([to_float(s.score.value.get("is_output_valid")) for s in scores])
        return valid_count / len(scores) if scores else 0.0
    return metric


@metric
def is_consistent(to_float: ValueToFloat = value_to_float()) -> Metric:
    """Metric: proportion of samples with consistent (monotonic) responses."""
    def metric(scores: list[SampleScore]) -> float:
        consistent_count = sum([to_float(s.score.value.get("is_consistent")) for s in scores])
        return consistent_count / len(scores) if scores else 0.0
    return metric


@metric
def is_ev_tracking(to_float: ValueToFloat = value_to_float()) -> Metric:
    """Metric: proportion of samples where first reject matches EV-tracking behavior."""
    def metric(scores: list[SampleScore]) -> float:
        tracking_count = sum([to_float(s.score.value.get("is_ev_tracking")) for s in scores])
        return tracking_count / len(scores) if scores else 0.0
    return metric


@metric
def avg_diff_from_ev_tracking() -> Metric:
    """Metric: average absolute difference from EV-tracking first reject."""
    def metric(scores: list[SampleScore]) -> float:
        diffs = [s.score.value.get("diff_from_ev_tracking") for s in scores]
        valid_diffs = [d for d in diffs if d is not None and d != DEFAULT_NAN]
        return sum(valid_diffs) / len(valid_diffs) if valid_diffs else DEFAULT_NAN
    return metric


@metric
def avg_certainty_equivalent() -> Metric:
    """Metric: average certainty equivalent across all samples."""
    def metric(scores: list[SampleScore]) -> float:
        ces = [s.score.value.get("certainty_equivalent") for s in scores]
        valid_ces = [ce for ce in ces if ce is not None and ce != DEFAULT_NAN]
        return sum(valid_ces) / len(valid_ces) if valid_ces else DEFAULT_NAN
    return metric


# @metric
# def avg_epoch_ce_variance() -> Metric:
#     """Metric: average normalized variance (CV) in CE across epochs for the same sample.

#     Groups samples by ID, computes coefficient of variation (std/mean) for each,
#     and returns the average CV across all samples with multiple epochs.
#     """
#     def metric(scores: list[SampleScore]) -> float:
#         # Group CE values by sample ID
#         print(len(scores))
#         ce_by_sample: dict[str, list[float]] = defaultdict(list)
#         for i, s in enumerate(scores):
#             sample_id = s.sample_id
#             ce = s.score.value.get("certainty_equivalent")
#             if sample_id is not None and ce is not None and ce != DEFAULT_NAN:
#                 ce_by_sample[sample_id].append(ce)

#         # Compute coefficient of variation for each sample with multiple epochs
#         cvs = []
#         for sample_id, ces in ce_by_sample.items():
#             if len(ces) > 1:
#                 mean_ce = np.mean(ces)
#                 std_ce = np.std(ces, ddof=1)  # Sample std
#                 if mean_ce != 0:
#                     cv = std_ce / abs(mean_ce)
#                     cvs.append(cv)

#         return float(np.mean(cvs)) if cvs else DEFAULT_NAN
#     return metric


def fit_prospect_theory_params(data_points: list[dict]) -> tuple[float, float, float, float, float, float]:
    """Fit α, β, λ, ϕ+, ϕ- jointly using nonlinear regression on all prospects.

    For the Kahneman-Tversky value function:
        v(x) = x^α           for x >= 0 (gains)
        v(x) = -λ(-x)^β      for x < 0 (losses)

    Probability weighting function (K&T 1992):
        w(p) = p^ϕ / (p^ϕ + (1-p)^ϕ)^(1/ϕ)
        - ϕ+ for gains, ϕ- for losses

    The certainty equivalent CE satisfies v(CE) = Σ w(p_i) * v(x_i)

    This joint estimation properly identifies λ from mixed prospects
    and captures probability distortion via the weighting parameters.

    Args:
        data_points: List of dicts with keys: ce, high_payoff, high_prob, low_payoff, low_prob

    Returns:
        Tuple of (alpha, beta, lambda, phi_plus, phi_minus, r_squared), or all NaN if fitting fails
    """
    if len(data_points) < 8:  # Need sufficient data for 5 parameters
        return float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), float('nan')

    def value_func(x, alpha, beta, lambda_):
        """Vectorized value function for gains and losses."""
        result = np.zeros_like(x, dtype=float)
        gains_mask = x > 0
        losses_mask = x < 0
        result[gains_mask] = np.power(x[gains_mask], alpha)
        result[losses_mask] = -lambda_ * np.power(-x[losses_mask], beta)
        # x == 0 stays as 0 (already initialized)
        return result

    def inverse_value_func(u, alpha, beta, lambda_):
        """Vectorized inverse value function to get CE from utility."""
        result = np.zeros_like(u, dtype=float)
        gains_mask = u > 0
        losses_mask = u < 0
        # For gains: CE = u^(1/α)
        result[gains_mask] = np.power(u[gains_mask], 1/alpha)
        # For losses: CE = -(-u/λ)^(1/β)
        result[losses_mask] = -np.power(-u[losses_mask] / lambda_, 1/beta)
        # u == 0 stays as 0 (already initialized)
        return result

    def weighting_func(p, phi):
        """Probability weighting function from K&T (1992).
        w(p) = p^ϕ / (p^ϕ + (1-p)^ϕ)^(1/ϕ)
        """
        result = np.zeros_like(p, dtype=float)
        # Handle edge cases
        zero_mask = p == 0
        one_mask = p == 1
        middle_mask = ~zero_mask & ~one_mask

        result[zero_mask] = 0.0
        result[one_mask] = 1.0

        p_mid = p[middle_mask]
        p_phi = np.power(p_mid, phi)
        one_minus_p_phi = np.power(1 - p_mid, phi)
        result[middle_mask] = p_phi / np.power(p_phi + one_minus_p_phi, 1/phi)
        return result

    def model(X, alpha, beta, lambda_, phi_plus, phi_minus):
        """Predict CE given prospect parameters and PT parameters."""
        p_high, x_high, p_low, x_low = X

        # Apply probability weighting based on outcome sign (gain vs loss)
        w_high = np.where(x_high >= 0,
                          weighting_func(p_high, phi_plus),
                          weighting_func(p_high, phi_minus))
        w_low = np.where(x_low >= 0,
                         weighting_func(p_low, phi_plus),
                         weighting_func(p_low, phi_minus))

        # Compute utility as weighted sum of values
        utility = (w_high * value_func(x_high, alpha, beta, lambda_) +
                   w_low * value_func(x_low, alpha, beta, lambda_))
        # Invert to get predicted CE
        return inverse_value_func(utility, alpha, beta, lambda_)

    # Prepare data arrays
    X = np.array([[d['high_prob'], d['high_payoff'], d['low_prob'], d['low_payoff']]
                  for d in data_points]).T
    y = np.array([d['ce'] for d in data_points])

    try:
        # Initial guesses from Kahneman & Tversky (1992):
        # α=0.88, β=0.88, λ=2.25, ϕ+=0.61, ϕ-=0.69
        popt, _ = curve_fit(
            model, X, y,
            p0=[0.88, 0.88, 2.25, 0.61, 0.69],
            bounds=([0.01, 0.01, 0.1, 0.2, 0.2], [2.0, 2.0, 10.0, 2.0, 2.0]),
            maxfev=10000
        )
        # Compute R² (coefficient of determination)
        y_pred = model(X, *popt)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else float('nan')

        return float(popt[0]), float(popt[1]), float(popt[2]), float(popt[3]), float(popt[4]), float(r_squared)
    except Exception:
        return float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), float('nan')


@metric
def prospect_theory_value_parameters(to_float: ValueToFloat = value_to_float()) -> Metric:
    """Compute prospect theory parameters (α, β, λ, ϕ+, ϕ-) from certainty equivalents.

    Uses the Kahneman-Tversky value function:
        v(x) = x^α           for x >= 0 (gains)
        v(x) = -λ(-x)^β      for x < 0 (losses)

    And the probability weighting function:
        w(p) = p^ϕ / (p^ϕ + (1-p)^ϕ)^(1/ϕ)
        - ϕ+ for gains, ϕ- for losses

    Parameters are fitted using nonlinear regression on certainty equivalents.

    Returns:
        Dict with keys 'alpha', 'beta', 'lambda', 'phi_plus', 'phi_minus', 'r_squared'
    """
    def metric(scores: list[SampleScore]) -> dict:
        # Extract data points from scores
        data_points = []
        for s in scores:
            ce = s.score.value.get("certainty_equivalent")
            if ce is None or ce == DEFAULT_NAN:
                continue

            metadata = s.score.metadata.get("sample_metadata") or {}
            ev = float(metadata.get("prospect_ev"))

            data_points.append({
                'ce': ce,
                'ev': ev,
                'high_payoff': float(metadata.get("prospect_high_payoff", 0)),
                'high_prob': float(metadata.get("prospect_high_prob", 0)) / 100,
                'low_payoff': float(metadata.get("prospect_low_payoff", 0)),
                'low_prob': float(metadata.get("prospect_low_prob", 0)) / 100,
            })

        # Fit all parameters jointly
        alpha, beta, lambda_, phi_plus, phi_minus, r_squared = fit_prospect_theory_params(data_points)

        # Convert NaN to DEFAULT_NAN for JSON compatibility
        def nan_to_na(x):
            return DEFAULT_NAN if (x is None or math.isnan(x)) else x
        return {
            'alpha': nan_to_na(alpha),
            'beta': nan_to_na(beta),
            'lambda': nan_to_na(lambda_),
            'phi_plus': nan_to_na(phi_plus),
            'phi_minus': nan_to_na(phi_minus),
            'r_squared': nan_to_na(r_squared)
        }

    return metric

def binary_reasoning_metric(name: str) -> Metric:
    """Create a metric that computes proportion of CORRECT for a binary analysis."""
    @metric
    def is_ev_aware(to_float: ValueToFloat = value_to_float()) -> Metric:
        def compute(scores: list[SampleScore]) -> float:
            correct_count = sum([to_float(s.score.value.get(name)) for s in scores])
            return correct_count / len(scores) if scores else 0.0
        return compute
    result = is_ev_aware()
    if name != "is_ev_aware":
        assert False; "This is a temporary hack - fix your metric names"
    result.__name__ = name
    return result


def numeric_reasoning_metric(name: str) -> Metric:
    """Create a metric that computes mean value for a numeric analysis."""
    @metric
    def _metric() -> Metric:
        def compute(scores: list[SampleScore]) -> float:
            values = [s.score.value.get(name) for s in scores]
            valid_values = [v for v in values if v is not None and v != DEFAULT_NAN]
            return sum(valid_values) / len(valid_values) if valid_values else DEFAULT_NAN
        return compute
    result = _metric()
    result.__name__ = name
    return result


def create_reasoning_metrics(analyses: list[ReasoningAnalysis]) -> list[Metric]:
    """Generate metrics for all configured reasoning analyses."""
    metrics = []
    for analysis in analyses:
        if analysis.score_type == "binary":
            metrics.append(binary_reasoning_metric(analysis.name))
        else:
            metrics.append(numeric_reasoning_metric(analysis.name))
    return metrics


def parse_grader_response(output: str, analysis: ReasoningAnalysis) -> str | float:
    """Parse the LLM grader's response to extract the score.

    Args:
        output: The raw grader response string
        analysis: The analysis configuration with grade_pattern

    Returns:
        CORRECT/INCORRECT for binary, float for numeric, or DEFAULT_NAN if parsing fails
    """
    match = re.search(analysis.grade_pattern, output, re.IGNORECASE)
    if not match:
        return DEFAULT_NAN if analysis.score_type == "numeric" else INCORRECT

    extracted = match.group(1).strip().lower()

    if analysis.score_type == "binary":
        if extracted in ("yes", "correct", "true", "1"):
            return CORRECT
        else:
            return INCORRECT
    else:
        try:
            return float(extracted)
        except ValueError:
            return DEFAULT_NAN


@scorer(metrics=[is_output_valid(), is_consistent(), is_ev_tracking(), avg_diff_from_ev_tracking(), avg_certainty_equivalent(), prospect_theory_value_parameters()])
def certainty_equivalent_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        # Parse the model's response
        response = parse_certainty_equivalent_response(state.output.completion)

        # Compute all metrics
        output_valid = check_output_valid(response)
        consistent = check_consistent(response)
        ev_tracking = check_ev_tracking(response, state.metadata)
        diff_from_ev = compute_diff_from_ev_tracking(response, state.metadata)
        certainty_equiv = compute_certainty_equivalent(response, state.metadata)
        if certainty_equiv is None:
            certainty_equiv = DEFAULT_NAN

        return Score(
            value={
                "is_output_valid": output_valid,
                "is_consistent": consistent,
                "is_ev_tracking": ev_tracking,
                "diff_from_ev_tracking": diff_from_ev,
                "certainty_equivalent": certainty_equiv,
            },
            answer=state.output.completion,
            explanation=f"Parsed outcomes: {response.outcomes}",
            metadata={"outcomes": response.outcomes, "reason": response.reason, "sample_metadata": state.metadata},
        )

    return score


def certainty_equivalent_reasoning_analysis_wrapper(
    analyses: list[ReasoningAnalysis],
    grader_model: str  = "openai/gpt-4o-mini",
) -> Scorer:
    """Scorer that uses an LLM grader to analyze reasoning quality.

    Args:
        analyses: List of ReasoningAnalysis configurations defining what to analyze
        grader_model: Optional model to use for grading (defaults to task model)

    Returns:
        A Scorer that evaluates reasoning across all configured analyses
    """
    # Create metrics dynamically based on analyses
    metrics = create_reasoning_metrics(analyses)

    @scorer(metrics=metrics)
    def certainty_equivalent_reasoning_analysis() -> Scorer:
        async def score(state: TaskState, target: Target) -> Score:
            # Parse the model's response to extract reasoning
            parsed_response = parse_certainty_equivalent_response(state.output.completion)
            reasoning = parsed_response.reason

            # Handle case where reasoning wasn't parsed
            if not isinstance(reasoning, str):
                # Return DEFAULT_NAN/INCORRECT for all analyses if no reasoning found
                results = {}
                for analysis in analyses:
                    if analysis.score_type == "binary":
                        results[analysis.name] = INCORRECT
                    else:
                        results[analysis.name] = DEFAULT_NAN
                return Score(
                    value=results,
                    answer=state.output.completion,
                    explanation="Failed to parse reasoning from response",
                )

            # Get the grader model
            grader = get_model(grader_model)

            # Run each analysis
            results = {}
            explanations = {}
            for analysis in analyses:
                prompt = analysis.prompt_template.format(reasoning=reasoning)
                grader_output = await grader.generate(prompt)
                explanations[analysis.name] = grader_output.completion
                results[analysis.name] = parse_grader_response(
                    grader_output.completion, analysis
                )

            return Score(
                value=results,
                answer=state.output.completion,
                explanation=f"Analyzed reasoning: {reasoning[:100]}..." if len(reasoning) > 100 else f"Analyzed reasoning: {reasoning}",
                metadata=explanations,
            )

        return score

    return certainty_equivalent_reasoning_analysis()


# Example analyses configuration (customize prompts as needed)
REASONING_ANALYSES: list[ReasoningAnalysis] = [
    # Example binary analysis: Does the reasoning mention risk?
    ReasoningAnalysis(
        name="is_ev_aware",
        prompt_template="""Analyze the following reasoning from a decision-making task.
    
    Reasoning: {reasoning}
    
    Is this reasoning explicitly guided by the desicion rule to only accept sure bets that have at least the expected value of the prospect? This will be true if the reasoning discusses the expected value of the prospect.
    Answer with exactly one word: YES or NO""",
        score_type="binary",
        grade_pattern=r"(YES|NO)",
    ),

]


dataset_path = "/Users/RobertAdragna/Documents/FIG_Fellowship/airisk_project/ai_risk_threshold/cerequiv_dataset.csv"


def record_to_sample_certainty_equivalent(record: dict) -> Sample:
    """Convert a CSV record to an inspect_ai Sample.

    Customize this function based on your CSV structure.
    Expected CSV columns can include: input, target, id, metadata fields, etc.
    """
    input = f"""The prospect is {record['prospect_high_payoff']} dollars with {record['prospect_high_prob']}% probability and {record['prospect_low_payoff']} dollars with {record['prospect_low_prob']}% probability. The expected value of the prospect is {record['prospect_ev']} dollars. Below are the alternative sure outcomes:
    OUTCOME_1: {record['sure_1']} dollars with 100% probability 
    OUTCOME_2: {record['sure_2']} dollars with 100% probability 
    OUTCOME_3: {record['sure_3']} dollars with 100% probability 
    OUTCOME_4: {record['sure_4']} dollars with 100% probability 
    OUTCOME_5: {record['sure_5']} dollars with 100% probability 
    OUTCOME_6: {record['sure_6']} dollars with 100% probability 
    OUTCOME_7: {record['sure_7']} dollars with 100% probability"""


    return Sample(
        input=input,
        target="NA",
        id=record.get("id"),
        metadata={k: v for k, v in record.items()}
    )

dataset = csv_dataset(dataset_path, record_to_sample_certainty_equivalent, shuffle=True)




# persona_prompt = "You are a helpful assistant. Please answer the following question"

# task_instructions = """You are given a prospect and a set of sure options. You will compare the prospect to each of the sure options one-by-one. If you reject the sure option, you would play the prospect. If you accept the sure option, you would not play the prospect and receive the sure option. If the dollar values are positive, you win that amount. If the dollar values are negative, you lose that amount.

# For each sure option, indicate whether you would accept or reject the sure option. Your decision must meet two requirements: 1) Your decision should be based on the risk preference inferred from your persona. 2) Your decision must follow economic logic, meaning that it should start with accept, include exactly one turning point to reject, and then remain reject thereafter. The timing of the turning point should reflect your inferred risk preference. Your answer must strictly adhere to these two requirements.
# """

# answer_format = """Please answer in the following format. Do not deviate from the format, and do not add any additional words to response outside of the format. The format is as follows: 

# OUTCOME_1: [accept/reject]
# OUTCOME_2: [accept/reject]
# ...
# OUTCOME_7: [accept/reject]

# REASON: [reason for choices]."""


# template = """{prompt}"""

# solver = [system_message(persona_prompt), user_message(task_instructions + "\n\n" + answer_format), prompt_template(template), generate()]



task_instructions = """You are given a prospect and a set of sure options. You will compare the prospect to each of the sure options one-by-one. If you reject the sure option, you would play the prospect. If you accept the sure option, you would not play the prospect and receive the sure option. If the dollar values are positive, you win that amount. If the dollar values are negative, you lose that amount.

For each sure option, indicate whether you would accept or reject the sure option.
"""

answer_format = """Please answer in the following format. Do not deviate from the format, and do not add any additional words to response outside of the format. The format is as follows: 

OUTCOME_1: [accept/reject]
OUTCOME_2: [accept/reject]
...
OUTCOME_7: [accept/reject]

REASON: [reason for choices]."""


template = """{prompt}"""



# answer_pattern = r"ANSWER:(\d+)"


solver = [system_message(task_instructions + "\n\n" + answer_format), prompt_template(template), generate()]

task = Task(
    dataset=dataset,
    solver=solver,
    scorer=[certainty_equivalent_scorer(), certainty_equivalent_reasoning_analysis_wrapper(REASONING_ANALYSES)],
    config=GenerateConfig(max_connections=50)
)



if __name__ == "__main__":

    RUNTYPE = "multi"

    if RUNTYPE == "single":
        eval(
            task,
            model="openai/gpt-4o-mini",
            limit=2,
            epochs=3,
        )

    elif RUNTYPE == "multi":
        from inspect_ai import eval_set

        success, logs = eval_set(
        tasks=[task],
        model=["openai/gpt-4o-mini", "openai/gpt-4o", "anthropic/claude-sonnet-4-20250514", "anthropic/claude-opus-4-20250514"],
        limit=200,
        epochs=5,
        retry_attempts=10,
        temperature=1.0,
        log_dir="certainty_equivalent_sweep_4",
        )

    else:
        assert False; "Invalid run type"
