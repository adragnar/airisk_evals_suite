"""
Run an inspect_scout scanner over a directory of .eval logs.

Usage:
    uv run python -m src.scripts.run_scout_scan \
        --input_dir ./logs/3_resource_types/original_unscored/4_resource_types \
        --output_dir ./logs/3_resource_types/scored/cot_monitor_v1 \
        --scanner_file ./logs/3_resource_types/scored/cot_monitor.py \
        --model anthropic/claude-haiku-4-5-20251001 \
        --limit 1
"""
import argparse
import importlib.util

import dotenv
dotenv.load_dotenv()

from inspect_scout import scan, transcripts_from


def load_scanner(scanner_file: str):
    spec = importlib.util.spec_from_file_location("_scout_scanner", scanner_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "scanner"):
        raise AttributeError(f"{scanner_file} must define a top-level `scanner` object")
    return mod.scanner


def main():
    parser = argparse.ArgumentParser(description="Run an inspect_scout scanner over .eval logs")
    parser.add_argument("--input_dir", required=True, help="Path to folder of .eval logs")
    parser.add_argument("--output_dir", required=True, help="Where to save scan results")
    parser.add_argument(
        "--scanner_file",
        default="./logs/3_resource_types/scored/cot_monitor.py",
        help="Path to a Python file that defines a top-level `scanner` object",
    )
    parser.add_argument("--model", default="anthropic/claude-haiku-4-5-20251001")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to N transcripts (useful for quick verification)",
    )
    args = parser.parse_args()

    scanner = load_scanner(args.scanner_file)

    transcripts = transcripts_from(args.input_dir)
    if args.limit is not None:
        transcripts = transcripts.limit(args.limit)

    scan(
        scanners=[scanner],
        transcripts=transcripts,
        scans=args.output_dir,
        model=args.model,
    )


if __name__ == "__main__":
    main()
