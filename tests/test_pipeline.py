"""End-to-end smoke test of the pipeline (LLM disabled — no network needed)."""

from pathlib import Path

from core.pipeline import decide_status, run_pipeline
from core.schema import BatchStatus, Finding, ReasonCode, Severity, Source

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BATCH = PROJECT_ROOT / "sample_data" / "batch.csv"
BASELINE = PROJECT_ROOT / "sample_data" / "baseline.csv"


def test_decide_status_gate():
    high = Finding(record_id="x", reason_code=ReasonCode.INVALID_EMAIL_FORMAT,
                   severity=Severity.HIGH, source=Source.RULE, suggested_action="fix")
    low = Finding(record_id="y", reason_code=ReasonCode.INVALID_VALUE,
                  severity=Severity.LOW, source=Source.RULE, suggested_action="fix")
    assert decide_status([]) == BatchStatus.PASS
    assert decide_status([low]) == BatchStatus.REVIEW
    assert decide_status([high, low]) == BatchStatus.BLOCK


def test_pipeline_no_llm_finds_hard_errors_and_drift():
    report = run_pipeline(BATCH, baseline_path=BASELINE, use_llm=False)

    codes = {f.reason_code for f in report.findings}
    # rules layer
    assert ReasonCode.INVALID_EMAIL_FORMAT in codes
    assert ReasonCode.MISSING_REQUIRED_FIELD in codes
    assert ReasonCode.DUPLICATE_ID in codes
    assert ReasonCode.INVALID_VALUE in codes
    # stats layer (phone completeness drops vs baseline)
    assert ReasonCode.DISTRIBUTION_DRIFT in codes
    # a hard error is HIGH severity -> batch must be blocked
    assert report.batch_status == BatchStatus.BLOCK
    # LLM disabled -> no token spend
    assert report.token_cost is None
