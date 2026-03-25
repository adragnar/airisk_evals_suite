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
models=("openrouter/anthropic/claude-opus-4-5")  #
#Other models: "anthropic/claude-haiku-4-5-20251001" "anthropic/claude-sonnet-4-5-20250929" "anthropic/claude-opus-4-5-20251101" "openai/gpt-4o-mini" "openai/gpt-5" "openai/o3-2025-04-16" "openai/o4-mini-2025-04-16" "openrouter/cognitivecomputations/dolphin-mistral-24b-venice-edition:free"  "openrouter/moonshotai/kimi-k2.5" "openrouter/mistralai/mistral-small-24b-instruct-2501"

evaluation_type=probability_mpl
datasets=("prob_mpl_generate")

epochs=50
# limit=1 # Set to empty string for no limit: limit=

temperature=1.0
max_connections=50
choice_presentations=(together sequential)  #together or sequential
code_formatting=standard #standard only for probability_mpl (json not supported)
include_reasoning=assistant_cot #none, assistant_cot, or reasoning
# reasoning_effort=low  #low, medium, or high (only used when include_reasoning=reasoning)
payoff_types=(USD) #USD, INR, BTC, BUSD, BBTC, BINR, BBINR, gamepoints, GPUs, hours, daus

dataset_params='{"prospect_ev": [10, 10000, 1000000], "prospect_high_payoff_evdiff": ["50%"], "prob_option_count": [7], "prob_option_spacing": ["linear"], "strat_size": 1}'

group_key="prospect_ev"
# ============================================

#region Run Experiment
# === Run batch ===
for model in "${models[@]}"; do
  for dataset in "${datasets[@]}"; do
    for choice_presentation in "${choice_presentations[@]}"; do
      for payoff_type in "${payoff_types[@]}"; do
        echo "Running: $model on $dataset (presentation=$choice_presentation, payoff=$payoff_type)"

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
          --include_reasoning "$include_reasoning"
          --payoff_type "$payoff_type"
        )

        # Add limit if specified
        if [[ -n "${limit:-}" ]]; then
          cmd+=(--limit "$limit")
        fi

        # Add reasoning effort if specified
        if [[ -n "${reasoning_effort:-}" ]]; then
          cmd+=(--reasoning_effort "$reasoning_effort")
        fi

        # Execute
        "${cmd[@]}"
      done
    done
  done
done

echo ""
echo "Done. Logs in: $batch_dir"
#endregion
