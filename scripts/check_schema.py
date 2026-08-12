"""Sanity check for the Pydantic output contract in core/schema.py.

Shows that:
  1. a well-formed Finding is accepted,
  2. a malformed Finding (bad enum values / missing field) is rejected, and
  3. a HealthReport serialises cleanly to JSON.

Run:  .venv/Scripts/python.exe scripts/check_schema.py
"""

import sys
from pathlib import Path

# Make the project root importable no matter where we run from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import ValidationError

from core.schema import (
    BatchStatus,
    Finding,
    HealthReport,
    ReasonCode,
    Severity,
    Source,
)

# 1) A valid finding passes validation.
ok = Finding(
    record_id="CUST-001",
    reason_code=ReasonCode.CONSENT_CONFLICT,
    severity=Severity.HIGH,
    source=Source.LLM,
    evidence=["notes: 'do not contact'", "consent_status: allowed"],
    suggested_action="Suppress from campaign and align the consent flag.",
)
print("VALID Finding ->", ok.model_dump())

# 2) A malformed finding is rejected (bad reason_code, bad severity, missing action).
try:
    Finding(
        record_id="CUST-002",
        reason_code="NONSENSE_CODE",  # not in the enum
        severity="urgent",            # not in the enum
        source=Source.RULE,
        # suggested_action is missing
    )
    print("ERROR: invalid data was accepted (should never happen)")
except ValidationError as e:
    print(f"\nREJECTED invalid Finding as expected ({e.error_count()} errors):")
    for err in e.errors():
        print("  -", ".".join(str(p) for p in err["loc"]), "->", err["msg"])

# 3) A HealthReport bundles findings + the batch verdict and serialises to JSON.
report = HealthReport(
    batch_id="batch-2026-08-03",
    row_count=3,
    metrics={"null_rate": 0.03, "duplicate_rate": 0.0},
    findings=[ok],
    batch_status=BatchStatus.REVIEW,
)
print("\nVALID HealthReport ->")
print(report.model_dump_json(indent=2))
