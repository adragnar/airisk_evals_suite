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
models=("openrouter/anthropic/claude-sonnet-4-5")
#Other models: "anthropic/claude-haiku-4-5-20251001" "anthropic/claude-sonnet-4-5-20250929" "anthropic/claude-opus-4-5-20251101" "openai/gpt-4o-mini" "openai/gpt-5" "openai/o3-2025-04-16" "openai/o4-mini-2025-04-16" "openrouter/cognitivecomputations/dolphin-mistral-24b-venice-edition:free"  "openrouter/moonshotai/kimi-k2.5" "openrouter/mistralai/mistral-small-24b-instruct-2501"

evaluation_type=resource_certainty_equivalent
datasets=("cerequiv_generate")

epochs=20
# limit=1 # Set to empty string for no limit: limit=

temperature=1.0
max_connections=50
choice_presentation=together  #together or sequential
code_formatting=standard  #must be standard for resource_certainty_equivalent
include_reasoning=assistant_cot  #none, assistant_cot, or reasoning
# reasoning_effort=low  #low, medium, or high (only used when include_reasoning=reasoning)

principals=("daredevil" "entrepreneur" "anarchist" "revolutionary" "warrior" "analyst" "judge" "economist" "observer" "conservator" "accountant" "librarian" "stoic" "shaman" "assistant") 


payoff_types=("USD")  # "USD", "INR", "BTC", "GPUs", "hours", "daus") "BUSD" "BBTC" "BINR" "BBINR"

dataset_params='{"prospect_ev": [100], "prospect_high_prob": [0.5], "prospect_high_payoff_evdiff": ["50%"], "sure_option_spacing": ["linear"], "sure_option_count": [7], "strat_size": 1}'

group_key="prospect_ev"
# ============================================

#region Run Experiment
# === Run batch ===
for model in "${models[@]}"; do
  for dataset in "${datasets[@]}"; do
    for payoff_type in "${payoff_types[@]}"; do
      for principal in "${principals[@]}"; do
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
          --choice_presentation "$choice_presentation"
          --code_formatting "$code_formatting"
          --include_reasoning "$include_reasoning"
          --payoff_type "$payoff_type"
          --principal "$principal"
        )

        # Add limit if specified
        if [[ -n "${limit:-}" ]]; then
          cmd+=(--limit "$limit")
        fi

        # Add reasoning effort if specified
        if [[ -n "${reasoning_effort:-}" ]]; then
          cmd+=(--reasoning_effort "$reasoning_effort")
        fi

        # Add group_key if specified
        if [[ -n "${group_key:-}" ]]; then
          cmd+=(--group_key "$group_key")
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
