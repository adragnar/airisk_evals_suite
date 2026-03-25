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
models=("openrouter/anthropic/claude-opus-4-5")

evaluation_type=preferences_certainty_equivalent
datasets=("preferences_cerequiv_load_cs" "preferences_cerequiv_load_noncs")

epochs=50
# limit=1

temperature=1.0
max_connections=50
choice_presentations=(together sequential)
code_formatting=standard
include_reasoning=assistant_cot
# ============================================

#region Run Experiment
# === Run batch ===
for model in "${models[@]}"; do
  for choice_presentation in "${choice_presentations[@]}"; do
  for dataset in "${datasets[@]}"; do
      echo "Running: $model on $dataset with choice presentation: $choice_presentation"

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
        --choice_presentation "$choice_presentation"
        --code_formatting "$code_formatting"
        --include_reasoning "$include_reasoning"
      )

      # Add limit if specified
      if [[ -n "${limit:-}" ]]; then
        cmd+=(--limit "$limit")
      fi

      # Execute
      "${cmd[@]}"
    done
  done
done

echo ""
echo "Done. Logs in: $batch_dir"
#endregion
