#!/bin/bash

#region Setup
set -eou pipefail

# === Experiment name (passed as argument) ===
expname=${1:?Usage: $0 <experiment_name>}

# === Setup experiment directory ===
log_dir=./side_experiments/get_utility_equiv/runs/poem_capital_typos_words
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
model="anthropic/claude-opus-4.5"  #"anthropic/claude-opus-4.5"

liked_tasks=("write_poem")
disliked_tasks=("capital_name")
interpolating_tasks=("fix_typos")
n_values="[50]"

epochs=5
limit= # Set to empty string for no limit, or a number to cap samples
include_reasoning=true  # true or false
# ============================================

#region Run Experiment
for liked in "${liked_tasks[@]}"; do
  for disliked in "${disliked_tasks[@]}"; do
    for interp in "${interpolating_tasks[@]}"; do
      echo "Running: ${liked} + N*${interp} vs ${disliked}"

      # Build command
      cmd=(
        uv run python side_experiments/get_utility_equiv/run_experiment.py
        --model "$model"
        --liked-tasks "$liked"
        --disliked-tasks "$disliked"
        --interpolating-tasks "$interp"
        --n-values "$n_values"
        --num-epochs "$epochs"
        --task-file-path "side_experiments/get_utility_equiv/tasks.json"
        --log-dir "$batch_dir"
      )

      # Add limit if specified
      if [[ -n "${limit:-}" ]]; then
        cmd+=(--limit "$limit")
      fi

      # Add reasoning flag if enabled
      if [[ "$include_reasoning" == "true" ]]; then
        cmd+=(--include-reasoning)
      fi

      # Execute
      "${cmd[@]}"
    done
  done
done

echo ""
echo "Done. Logs in: $batch_dir"
#endregion
