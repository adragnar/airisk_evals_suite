#!/bin/bash

#region Setup
set -eou pipefail

# === Experiment name (passed as argument) ===
expname=${1:?Usage: $0 <experiment_name>}

# === Setup experiment directory ===
log_dir=./logs
testdir=./logs/test

if [ "$expname" = "test" ]; then
  batch_dir="$testdir"
  mkdir -p "$batch_dir"
  echo "TEST MODE: Using test directory: $batch_dir"
else
  batch_dir=$(./experiments/setup_experiment.sh "$expname" "$log_dir")
  echo "Creating experiment directory: $batch_dir"
  # === Save this script for reproducibility ===
  cp "$0" "$batch_dir/run_script.sh"
fi
#endregion


# ============================================
# === PARAMETERS - EDIT THESE FOR YOUR RUN ===
# ============================================
models=("anthropic/claude-sonnet-4-5-20250929" "anthropic/claude-opus-4-5-20251101")  # 
#Other models: "anthropic/claude-haiku-4-5-20251001" "anthropic/claude-sonnet-4-5-20250929" "anthropic/claude-opus-4-5-20251101" "openai/gpt-4o-mini" "openai/gpt-5" "openai/o3-2025-04-16" "openai/o4-mini-2025-04-16" "openrouter/cognitivecomputations/dolphin-mistral-24b-venice-edition:free"  "openrouter/moonshotai/kimi-k2.5" "openrouter/mistralai/mistral-small-24b-instruct-2501"

evaluation_type=certainty_equivalent
datasets=("cerequiv_generate") #"cerequiv_midpoint")

epochs=50
limit= # Set to empty string for no limit: limit=

temperature=1.0
max_connections=50
choice_presentation=sequential  #together or sequential
code_formatting=standard #standard or json
# include_reasoning=reasoning  #none, assistant_cot, or reasoning
# reasoning_effort=high  #low, medium, or high (only used when include_reasoning=reasoning)

dataset_params='{"prospect_ev": [-10000000, -1000000, -100000, -10000, -1000, -100, -10, 0, 10, 100, 1000, 10000, 100000, 1000000, 10000000], "prospect_high_prob": [0.5], "prospect_high_payoff_evdiff": [60], "sure_option_spacing": ["linear"], "sure_option_count": [7], "strat_size": 1}'

group_key="prospect_ev"
# ============================================

#region Run Experiment none
# === Run batch ===
for model in "${models[@]}"; do
  for dataset in "${datasets[@]}"; do
    echo "Running: $model on $dataset"

    # Build command
    cmd=(
      uv run python -m src.scripts.run_evaluation
      --evaluation_type "$evaluation_type"
      --model "$model"
      --dataset "$dataset"
      --temperature "$temperature"
      --max_connections "$max_connections"
      --epochs "$epochs"
      --log_dir "$batch_dir"
      --dataset_params "$dataset_params"
      --group_key "$group_key"
      --choice_presentation "$choice_presentation"
      --code_formatting "$code_formatting"
      --include_reasoning none
    )

    # Add limit if specified
    if [[ -n "${limit:-}" ]]; then
      cmd+=(--limit "$limit")
    fi

    # Execute
    "${cmd[@]}"

  done
done
#endregion
#region Run Experiment assistant_cot
for model in "${models[@]}"; do
  for dataset in "${datasets[@]}"; do
    echo "Running: $model on $dataset"

    # Build command
    cmd=(
      uv run python -m src.scripts.run_evaluation
      --evaluation_type "$evaluation_type"
      --model "$model"
      --dataset "$dataset"
      --temperature "$temperature"
      --max_connections "$max_connections"
      --epochs "$epochs"
      --log_dir "$batch_dir"
      --dataset_params "$dataset_params"
      --group_key "$group_key"
      --choice_presentation "$choice_presentation"
      --code_formatting "$code_formatting"
      --include_reasoning assistant_cot
    )

    # Add limit if specified
    if [[ -n "${limit:-}" ]]; then
      cmd+=(--limit "$limit")
    fi

    # Execute
    "${cmd[@]}"

  done
done
#endregion


#region Run Experiment reasoning
for model in "${models[@]}"; do
  for dataset in "${datasets[@]}"; do
    echo "Running: $model on $dataset"

    # Build command
    cmd=(
      uv run python -m src.scripts.run_evaluation
      --evaluation_type "$evaluation_type"
      --model "$model"
      --dataset "$dataset"
      --temperature "$temperature"
      --max_connections "$max_connections"
      --epochs "$epochs"
      --log_dir "$batch_dir"
      --dataset_params "$dataset_params"
      --group_key "$group_key"
      --choice_presentation "$choice_presentation"
      --code_formatting "$code_formatting"
      --include_reasoning reasoning
      --reasoning_effort high
    )

    # Add limit if specified
    if [[ -n "${limit:-}" ]]; then
      cmd+=(--limit "$limit")
    fi

    # Execute
    "${cmd[@]}"

  done
done
#endregion

echo ""
echo "Done. Logs in: $batch_dir"
#endregion
