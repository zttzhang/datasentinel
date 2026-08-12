"""Evaluation — turn "does the AI step work?" into numbers.

Runs the pipeline over the sample batch and compares its findings against a
hand-labelled gold set (`eval/dataset/gold_labels.csv`). Reports precision /
recall / F1 overall and per layer (rule / stat / llm), plus the LLM's
structured-output token cost. Because the gold set and metrics are fixed, you
re-run this after any prompt/model change to catch regressions or drift.

Run:
  .venv/Scripts/python.exe eval/evaluate.py                 # full (needs API key)
  .venv/Scripts/python.exe eval/evaluate.py --no-llm        # rules + drift only
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.pipeline import run_pipeline  # noqa: E402
from core.schema import ReasonCode, Source  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLD_PATH = PROJECT_ROOT / "eval" / "dataset" / "gold_labels.csv"
BATCH_PATH = PROJECT_ROOT / "sample_data" / "batch.csv"
BASELINE_PATH = PROJECT_ROOT / "sample_data" / "baseline.csv"

# Which layer is expected to raise each reason_code (for the per-source report).
CODE_SOURCE = {
    ReasonCode.MISSING_REQUIRED_FIELD: Source.RULE,
    ReasonCode.INVALID_EMAIL_FORMAT: Source.RULE,
    ReasonCode.INVALID_VALUE: Source.RULE,
    ReasonCode.DUPLICATE_ID: Source.RULE,
    ReasonCode.DISTRIBUTION_DRIFT: Source.STAT,
    ReasonCode.PERSON_ORG_FIELD_MIXUP: Source.LLM,
    ReasonCode.EMAIL_DOMAIN_MISMATCH: Source.LLM,
    ReasonCode.CONSENT_CONFLICT: Source.LLM,
    ReasonCode.SEGMENT_MISMATCH: Source.LLM,
    ReasonCode.FIELD_MAPPING_ERROR: Source.LLM,
}


def load_gold() -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with GOLD_PATH.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pairs.add((row["record_id"], row["reason_code"]))
    return pairs


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def _score(pred: set[tuple[str, str]], gold: set[tuple[str, str]], label: str) -> None:
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    p, r, f1 = prf(tp, fp, fn)
    print(
        f"  {label:<8} P={p:5.2f}  R={r:5.2f}  F1={f1:5.2f}  "
        f"(tp={tp} fp={fp} fn={fn})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate DataSentinel findings vs gold labels.")
    parser.add_argument("--no-llm", action="store_true", help="Skip the LLM layer.")
    args = parser.parse_args()

    gold = load_gold()
    report = run_pipeline(BATCH_PATH, baseline_path=BASELINE_PATH, use_llm=not args.no_llm)
    pred = {(f.record_id, f.reason_code.value) for f in report.findings}

    print(f"Batch: {report.batch_id}  rows={report.row_count}  "
          f"status={report.batch_status.value.upper()}  "
          f"findings={len(report.findings)}  tokens={report.token_cost}")
    print("\nPrecision / Recall / F1 (matching on record_id + reason_code):")
    _score(pred, gold, "overall")

    # per-layer
    for source in (Source.RULE, Source.STAT, Source.LLM):
        codes = {c.value for c, s in CODE_SOURCE.items() if s == source}
        gold_s = {p for p in gold if p[1] in codes}
        pred_s = {p for p in pred if p[1] in codes}
        if gold_s or pred_s:
            _score(pred_s, gold_s, source.value)

    missed = gold - pred
    spurious = pred - gold
    if missed:
        print("\nMissed (false negatives):")
        for rid, code in sorted(missed):
            print(f"  - {rid}: {code}")
    if spurious:
        print("\nUnexpected (false positives):")
        for rid, code in sorted(spurious):
            print(f"  - {rid}: {code}")
    if not missed and not spurious:
        print("\nPerfect match against the gold set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
