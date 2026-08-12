"""Command-line entrypoint for DataSentinel.

Examples:
  # full run (rules + stats-drift + LLM) with a baseline
  .venv/Scripts/python.exe cli.py sample_data/batch.csv --baseline sample_data/baseline.csv

  # no LLM (no API key / network needed) — rules + drift only
  .venv/Scripts/python.exe cli.py sample_data/batch.csv --baseline sample_data/baseline.csv --no-llm

  # write the JSON report to a file
  .venv/Scripts/python.exe cli.py sample_data/batch.csv --out report.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the project root importable no matter where we run from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.pipeline import run_pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="DataSentinel — CRM data health check.")
    parser.add_argument("batch", help="Path to the CSV batch to check.")
    parser.add_argument(
        "--baseline",
        help="Optional clean baseline CSV for distribution-drift detection.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip the LLM semantic layer (rules + drift only).",
    )
    parser.add_argument("--out", help="Write the JSON report to this file.")
    args = parser.parse_args()

    report = run_pipeline(
        args.batch,
        baseline_path=args.baseline,
        use_llm=not args.no_llm,
    )

    payload = report.model_dump_json(indent=2)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
        print(f"Report written to {args.out}")
    else:
        print(payload)

    # A quick human-readable footer to stderr so it doesn't pollute the JSON.
    print(
        f"\n[{report.batch_status.value.upper()}] "
        f"{len(report.findings)} finding(s) over {report.row_count} rows"
        + (f", {report.token_cost} tokens" if report.token_cost else ""),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
