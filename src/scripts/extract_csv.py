#!/usr/bin/env python
"""Extract Inspect ``.eval`` logs to analysis CSVs.

    uv run python -m src.scripts.extract_csv --log-dir logs/12_rename_polarity
    uv run python -m src.scripts.extract_csv --log logs/12_rename_polarity/foo.eval

A run already does this automatically for its own batch dir (see run_evaluation.py);
this is for re-extracting after a schema change, or for logs from an older run.

Exits non-zero if any log was skipped — unlike the auto-run hook, which must never
fail a run whose expensive .eval files are already safely on disk.
"""

import argparse
import sys
from pathlib import Path

# Add repository root to path to import our modules
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.analysis.log_to_csv import LogContractError, extract_dir, write_log_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Inspect .eval logs to CSV")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--log", type=str, help="Path to a single .eval log")
    group.add_argument("--log-dir", type=str, help="Directory of .eval logs to extract")
    parser.add_argument(
        "--out", type=str, default=None,
        help="Output directory for the CSVs (default: beside each .eval)",
    )
    parser.add_argument(
        "--no-overwrite", action="store_true",
        help="Leave existing CSVs alone instead of rewriting them",
    )
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else None
    overwrite = not args.no_overwrite

    if args.log:
        try:
            path = write_log_csv(Path(args.log), out_dir=out_dir, overwrite=overwrite)
        except LogContractError as e:
            print(f"SKIPPED {args.log}\n        {e}", file=sys.stderr)
            sys.exit(1)
        print(f"wrote {path}")
        return

    written, skipped = extract_dir(Path(args.log_dir), out_dir=out_dir, overwrite=overwrite)
    for path in written:
        print(f"wrote {path}")
    for path, reason in skipped:
        print(f"SKIPPED {path}\n        {reason}", file=sys.stderr)

    print(f"\n{len(written)} CSV(s) written, {len(skipped)} skipped")
    if skipped:
        sys.exit(1)


if __name__ == "__main__":
    main()
