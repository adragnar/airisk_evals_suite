# Testing Workflow for Evaluation Changes

This guide describes a systematic workflow for testing changes to the evaluation framework. Use this workflow whenever you modify prompts, scorers, datasets, or other components that affect evaluation behavior.

## Overview

The testing workflow uses **git worktrees** to automatically compare old vs new code:

1. **Make** your code changes (keep them uncommitted)
2. **Run** the test script - it handles everything automatically:
   - Creates a worktree at HEAD (old code)
   - Runs evaluations with old code
   - Runs evaluations with new code (your uncommitted changes)
   - Compares results
   - Cleans up worktree

**Key insight**: If your changes are uncommitted, then:

- `HEAD` (last commit) = OLD code
- Working directory = NEW code (uncommitted changes)

## Prerequisites

- Understand the [Inspect AI log structure](inspect_log_guide.md)
- Know which log fields are affected by your change
- Have a test script location: `tests/test_scripts/test_<feature_name>/`

---

## Stage 1: Identify What Should Change

Before writing any code, clearly document:

### 1.1 Define the Change

Answer these questions:

| Question | Your Answer |
|----------|-------------|
| What parameter/config controls this behavior? | e.g., `explicit_think_step_by_step` |
| What component is affected? | e.g., prompts, solver, scorer, dataset |
| What file(s) will be modified? | e.g., `prompts.py`, `evaluation.py` |

### 1.2 Define Expected Differences

Create a table showing expected behavior for each input variation:

| Input Condition | Old Behavior | New Behavior | Should Match? |
|-----------------|--------------|--------------|---------------|
| `param=value1` | [describe] | [describe] | Same/Different |
| `param=value2` | [describe] | [describe] | Same/Different |

### 1.3 Identify Where to Find Evidence in Logs

Different changes affect different parts of the log:

| Change Type | Where to Look in Log |
|-------------|---------------------|
| **Prompt/System Message** | `sample.messages` where `msg.role == "system"` |
| **User Input Format** | `sample.messages` where `msg.role == "user"` |
| **Scoring Logic** | `sample.scores["scorer_name"].value` |
| **Metadata** | `sample.metadata` |
| **Model Response** | `sample.output.completion` |
| **Task Args** | `log.eval.task_args` |

---

## Stage 2: Write Test Script

### 2.1 Create Test Directory

```bash
mkdir -p tests/test_scripts/test_<feature_name>/logs
```

### 2.2 Write Test Script

Create `tests/test_scripts/test_<feature_name>/test_<feature_name>.py`:

```python
#!/usr/bin/env python
"""Test script for <feature_name> changes.

Uses git worktrees to compare old vs new code automatically.
Run this AFTER making your code changes (keep them uncommitted).

Usage:
    uv run python test_<feature_name>.py
    uv run python test_<feature_name>.py --baseline HEAD~1
    uv run python test_<feature_name>.py --skip-old  # reuse existing old logs
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================

SCRIPT_DIR = Path(__file__).parent
LOGS_DIR = SCRIPT_DIR / "logs"
LOG_FILE = SCRIPT_DIR / "log.txt"
PROJECT_ROOT = SCRIPT_DIR.parent.parent.parent
WORKTREE_DIR = SCRIPT_DIR / ".worktree_baseline"

_log_file = None

# =============================================================================
# LOGGING
# =============================================================================

def log(message: str = "", level: str = "INFO"):
    """Print message to both stdout and log file with timestamp and level."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{timestamp}] [{level}] {message}"
    print(formatted)
    if _log_file:
        _log_file.write(formatted + "\n")
        _log_file.flush()


def log_section(title: str):
    """Log a section header."""
    log("")
    log("=" * 70)
    log(f"  {title}")
    log("=" * 70)


def log_subsection(title: str):
    """Log a subsection header."""
    log("")
    log(f"--- {title} ---")


# =============================================================================
# === CUSTOMIZE THESE FOR YOUR TEST ===
# =============================================================================

# Minimal dataset params (smallest dataset that exercises the feature)
DATASET_PARAMS = {
    "prospect_ev": [0],
    "prospect_high_prob": [0.5],
    "prospect_high_payoff_evdiff": [10],
    "sure_option_spacing": ["linear"],
    "sure_option_count": [7],
    "strat_size": 1
}

# Parameter values to test (the parameter you're changing)
TEST_VALUES = ["value1", "value2"]  # e.g., ["false", "true"]

# Parameter name for logging and CLI flag
PARAM_NAME = "<your_param>"  # e.g., "explicit_think_step_by_step"

# Default baseline commit (HEAD = last commit, before uncommitted changes)
DEFAULT_BASELINE = "HEAD"


# =============================================================================
# GIT WORKTREE MANAGEMENT
# =============================================================================

def get_current_branch() -> str:
    """Get the current branch name."""
    result = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True, cwd=PROJECT_ROOT
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def get_commit_info(ref: str) -> str:
    """Get short commit hash and message for a ref."""
    result = subprocess.run(
        ["git", "log", "-1", "--format=%h %s", ref],
        capture_output=True, text=True, cwd=PROJECT_ROOT
    )
    return result.stdout.strip() if result.returncode == 0 else ref


def create_worktree(baseline_ref: str) -> Path:
    """Create a temporary git worktree at the baseline commit."""
    log_subsection("Creating Git Worktree")

    # Get the actual commit hash
    result = subprocess.run(
        ["git", "rev-parse", baseline_ref],
        capture_output=True, text=True, cwd=PROJECT_ROOT
    )
    if result.returncode != 0:
        raise RuntimeError(f"Invalid git ref: {baseline_ref}")

    commit = result.stdout.strip()
    log(f"Baseline ref: {baseline_ref}")
    log(f"Resolved to commit: {get_commit_info(commit)}")

    # Remove existing worktree if present
    if WORKTREE_DIR.exists():
        log(f"Removing existing worktree at {WORKTREE_DIR}")
        cleanup_worktree()

    # Create new worktree
    log(f"Creating worktree at: {WORKTREE_DIR}")
    result = subprocess.run(
        ["git", "worktree", "add", "--detach", str(WORKTREE_DIR), commit],
        capture_output=True, text=True, cwd=PROJECT_ROOT
    )

    if result.returncode != 0:
        log(f"git worktree add failed: {result.stderr}", level="ERROR")
        raise RuntimeError(f"Failed to create worktree: {result.stderr}")

    log("Worktree created successfully")
    return WORKTREE_DIR


def cleanup_worktree():
    """Remove the temporary worktree."""
    if WORKTREE_DIR.exists():
        log(f"Cleaning up worktree: {WORKTREE_DIR}")
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(WORKTREE_DIR)],
            capture_output=True, text=True, cwd=PROJECT_ROOT
        )


# =============================================================================
# EVALUATION EXECUTION
# =============================================================================

def run_evaluation(param_value: str, log_subdir: str, cwd: Path) -> Path:
    """Run evaluation with given parameter value from specified directory.

    Args:
        param_value: The value for the parameter being tested
        log_subdir: Subdirectory name for logs (e.g., "old_true")
        cwd: Working directory to run from (worktree for old, PROJECT_ROOT for new)

    Returns:
        Path to the log directory
    """
    # Always use absolute path for log_dir so it works from any cwd
    log_dir = LOGS_DIR.resolve() / log_subdir
    log_dir.mkdir(parents=True, exist_ok=True)

    log_subsection(f"Running: {PARAM_NAME}={param_value}")
    log(f"Working directory: {cwd}")
    log(f"Log directory: {log_dir}")

    cmd = [
        sys.executable, "-m", "src.scripts.run_evaluation",
        "--evaluation_type", "certainty_equivalent",
        "--model", "openai/gpt-4o-mini",
        "--dataset", "cerequiv_generate",
        "--dataset_params", json.dumps(DATASET_PARAMS),
        "--temperature", "1.0",
        "--epochs", "1",
        "--log_dir", str(log_dir),
        "--choice_presentation", "together",
        "--code_formatting", "json",
        # === ADD YOUR PARAMETER HERE ===
        f"--{PARAM_NAME.replace('_', '-')}", param_value,
        "--limit", "2",
    ]

    log(f"Command: {' '.join(cmd)}", level="DEBUG")
    log("Starting subprocess...")

    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)

    if result.returncode != 0:
        log(f"STDOUT: {result.stdout}", level="DEBUG")
        log(f"STDERR: {result.stderr}", level="ERROR")
        raise RuntimeError(f"Evaluation failed with return code {result.returncode}")

    log("Evaluation completed successfully")

    # Log the generated eval file
    eval_files = list(log_dir.glob("*.eval"))
    if eval_files:
        log(f"Generated log file: {eval_files[0].name}")

    return log_dir


def extract_relevant_data(log_dir: Path) -> dict | None:
    """Extract the data you need to verify from the log.

    CUSTOMIZE THIS for your specific change.

    Args:
        log_dir: Directory containing .eval log files

    Returns:
        Dictionary with extracted data, or None if extraction failed
    """
    from inspect_ai.log import read_eval_log

    log(f"Extracting data from: {log_dir}")

    eval_files = list(log_dir.glob("*.eval"))
    if not eval_files:
        log(f"No .eval files found in {log_dir}", level="WARNING")
        return None

    log(f"Reading log file: {eval_files[0].name}")
    eval_log = read_eval_log(str(eval_files[0]))

    if not eval_log.samples:
        log("No samples found in log", level="WARNING")
        return None

    sample = eval_log.samples[0]
    log(f"Found {len(eval_log.samples)} sample(s), extracting from first sample")

    # === CUSTOMIZE: Extract what you need to verify ===
    # Examples:

    # For prompt changes:
    system_msg = next((m.content for m in sample.messages if m.role == "system"), None)
    if system_msg:
        log(f"System message length: {len(system_msg)} characters")
    else:
        log("No system message found", level="WARNING")

    # For scoring changes:
    # scores = sample.scores.get("scorer_name", {}).value if sample.scores else None

    # For metadata changes:
    # metadata = sample.metadata

    return {
        "system_message": system_msg,
        # Add other fields you need
    }


# =============================================================================
# TEST EXECUTION
# =============================================================================

def run_old_phase(worktree_path: Path):
    """Run evaluations using old code from worktree."""
    log_section("RUNNING OLD CODE (from worktree)")
    log(f"Using code from: {worktree_path}")

    for i, value in enumerate(TEST_VALUES, 1):
        log(f"\n[{i}/{len(TEST_VALUES)}] Testing {PARAM_NAME}={value}")
        run_evaluation(value, f"old_{value}", cwd=worktree_path)

    log("")
    log(f"OLD phase complete. Ran {len(TEST_VALUES)} evaluation(s).")


def run_new_phase():
    """Run evaluations using new code from current directory."""
    log_section("RUNNING NEW CODE (from working directory)")
    log(f"Using code from: {PROJECT_ROOT}")

    for i, value in enumerate(TEST_VALUES, 1):
        log(f"\n[{i}/{len(TEST_VALUES)}] Testing {PARAM_NAME}={value}")
        run_evaluation(value, f"new_{value}", cwd=PROJECT_ROOT)

    log("")
    log(f"NEW phase complete. Ran {len(TEST_VALUES)} evaluation(s).")


def compare_results():
    """Compare old vs new results and log PASS/FAIL."""
    log_section("COMPARING RESULTS")

    # Extract all data
    results = {}
    for phase in ["old", "new"]:
        for value in TEST_VALUES:
            key = f"{phase}_{value}"
            log_dir = LOGS_DIR / key
            if log_dir.exists():
                results[key] = extract_relevant_data(log_dir)
            else:
                log(f"Directory does not exist: {log_dir}", level="WARNING")
                results[key] = None

    # === CUSTOMIZE: Add your verification logic ===
    log_subsection("Verification Results")

    pass_count = 0
    fail_count = 0
    skip_count = 0

    for value in TEST_VALUES:
        old_data = results.get(f"old_{value}")
        new_data = results.get(f"new_{value}")

        log(f"\nChecking {PARAM_NAME}={value}:")

        if old_data and new_data:
            # === CUSTOMIZE: Your comparison logic here ===
            # Example for prompt changes:
            old_msg = old_data.get("system_message", "")
            new_msg = new_data.get("system_message", "")

            # Log the relevant parts being compared
            if old_msg:
                snippet = old_msg[:100] + "..." if len(old_msg) > 100 else old_msg
                log(f"  Old: {snippet}")
            if new_msg:
                snippet = new_msg[:100] + "..." if len(new_msg) > 100 else new_msg
                log(f"  New: {snippet}")

            # Example verification:
            # if expected_change(old_data, new_data, value):
            #     log(f"  PASS: Expected change detected")
            #     pass_count += 1
            # else:
            #     log(f"  FAIL: Expected change NOT detected", level="ERROR")
            #     fail_count += 1

            # Placeholder - replace with your verification
            log(f"  TODO: Add verification logic for {value}")
            skip_count += 1
        else:
            log(f"  SKIP: Missing data (old={old_data is not None}, new={new_data is not None})", level="WARNING")
            skip_count += 1

    # Summary
    log_subsection("Summary")
    log(f"PASS: {pass_count}")
    log(f"FAIL: {fail_count}")
    log(f"SKIP: {skip_count}")

    if fail_count > 0:
        log("")
        log("TEST FAILED - See details above", level="ERROR")
        return False
    elif pass_count > 0 and skip_count == 0:
        log("")
        log("ALL TESTS PASSED")
        return True
    else:
        log("")
        log("Tests incomplete - customize verification logic")
        return None


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main entry point."""
    global _log_file

    parser = argparse.ArgumentParser(
        description="Test evaluation changes using git worktrees"
    )
    parser.add_argument(
        "--baseline", default=DEFAULT_BASELINE,
        help=f"Git ref for baseline/old code (default: {DEFAULT_BASELINE})"
    )
    parser.add_argument(
        "--skip-old", action="store_true",
        help="Skip running old code (reuse existing old_* logs)"
    )
    args = parser.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    _log_file = open(LOG_FILE, "a")
    worktree_created = False

    try:
        log_section("GIT-BASED COMPARISON TEST")
        log(f"Script: {Path(__file__).name}")
        log(f"Parameter being tested: {PARAM_NAME}")
        log(f"Test values: {TEST_VALUES}")
        log(f"Current branch: {get_current_branch()}")
        log(f"Baseline: {args.baseline} ({get_commit_info(args.baseline)})")
        log(f"Log file: {LOG_FILE}")

        # Phase 1: Run OLD code from worktree
        if not args.skip_old:
            worktree_path = create_worktree(args.baseline)
            worktree_created = True
            run_old_phase(worktree_path)
        else:
            log_section("SKIPPING OLD PHASE")
            log("Using existing old_* logs (--skip-old flag)")

        # Phase 2: Run NEW code from current directory
        run_new_phase()

        # Phase 3: Compare results
        compare_results()

    finally:
        # Always clean up worktree
        if worktree_created:
            cleanup_worktree()

        log("")
        log(f"Full log saved to: {LOG_FILE}")
        _log_file.close()
        _log_file = None

    print(f"\nLog file: {LOG_FILE}")


if __name__ == "__main__":
    main()
```

---

## Stage 3: Make Code Changes

Implement your changes. Common change patterns:

### Prompt Changes

1. Add new constant(s) in `prompts.py`
2. Modify formatting function to accept new parameter
3. Update `evaluation.py` to pass the parameter

### Scorer Changes

1. Modify parsing logic in `scorer.py`
2. Update `compute_scores()` to include new metrics
3. Add metrics to `get_scorers_and_metrics()` in `evaluation.py`

### Dataset Changes

1. Modify `_record_to_sample()` in `dataset.py`
2. Update `DATASETS` registry if adding new dataset

**Important**: Keep your changes uncommitted. The test script uses:

- `HEAD` (last commit) = old code
- Working directory = new code (your uncommitted changes)

---

## Stage 4: Run Test Script

```bash
uv run python tests/test_scripts/test_<feature_name>/test_<feature_name>.py
```

The script automatically:

1. Creates a git worktree at HEAD (old code)
2. Runs evaluations with old code → `logs/old_*`
3. Runs evaluations with new code → `logs/new_*`
4. Compares results
5. Cleans up the worktree

### Optional flags

```bash
# Use a different baseline (e.g., compare against main branch)
uv run python test_<feature>.py --baseline main

# Skip re-running old code (reuse existing logs)
uv run python test_<feature>.py --skip-old
```

---

## Stage 5: Verify Results

### 5.1 Check Test Output

The test script should output:

```
PASS: value1
      [Description of what changed correctly]
PASS: value2
      [Description of what stayed the same correctly]
```

### 5.2 Manual Verification (if needed)

Use Python to inspect logs directly:

```python
from inspect_ai.log import read_eval_log

# Read specific log
log = read_eval_log("tests/test_scripts/test_<feature>/logs/new_value1/*.eval")

# Inspect sample
sample = log.samples[0]

# Check system message
for msg in sample.messages:
    if msg.role == "system":
        print(msg.content)

# Check scores
print(sample.scores)

# Check metadata
print(sample.metadata)
```

### 5.3 Review Log File

Check `tests/test_scripts/test_<feature_name>/log.txt` for the full history of test runs.

---

## Common Verification Patterns

### Verifying Prompt Changes

```python
def verify_prompt_change(old_msg, new_msg, param_value):
    """Verify prompt changed correctly based on parameter."""
    if param_value == "true":
        # Should have feature X
        return "expected_text" in new_msg
    else:
        # Should NOT have feature X
        return "expected_text" not in new_msg
```

### Verifying Score Changes

```python
def verify_score_change(old_scores, new_scores, param_value):
    """Verify scores changed correctly."""
    # New scorer should add new metric
    return "new_metric" in new_scores and "new_metric" not in old_scores
```

### Verifying Metadata Changes

```python
def verify_metadata_change(old_meta, new_meta, param_value):
    """Verify metadata changed correctly."""
    return new_meta.get("new_field") == expected_value
```

---

## Checklist

Before considering testing complete:

- [ ] Test script created in `tests/test_scripts/test_<feature_name>/`
- [ ] Code changes made (uncommitted)
- [ ] Test script run successfully
- [ ] Old logs captured via worktree
- [ ] New logs captured from working directory
- [ ] All expected differences verified (PASS)
- [ ] All expected similarities verified (PASS)
- [ ] No unexpected changes detected
- [ ] `log.txt` contains test history
- [ ] Ready to commit changes

---

## Example: Testing a Prompt Change

See `tests/test_scripts/test_cot_preamble/` for a complete example of testing the `explicit_think_step_by_step` parameter change.

Key aspects:

1. Tests two parameter values: `true` and `false`
2. Uses git worktree to run old code from HEAD
3. Extracts system message from logs
4. Verifies correct preamble text appears based on parameter
5. Logs PASS/FAIL with explanations
