"""The output contract accepts good findings and rejects malformed ones."""

import pytest
from pydantic import ValidationError

from core.schema import (
    BatchStatus,
    Finding,
    HealthReport,
    ReasonCode,
    Severity,
    Source,
)


def test_valid_finding_roundtrips():
    f = Finding(
        record_id="BT-008",
        reason_code=ReasonCode.CONSENT_CONFLICT,
        severity=Severity.HIGH,
        source=Source.LLM,
        evidence=["notes: do not contact", "consent: granted"],
        suggested_action="Suppress from campaign.",
    )
    assert f.model_dump()["reason_code"] == "CONSENT_CONFLICT"


def test_invalid_enum_is_rejected():
    with pytest.raises(ValidationError):
        Finding(
            record_id="X",
            reason_code="NONSENSE",  # type: ignore[arg-type]  # not in the enum
            severity="urgent",       # type: ignore[arg-type]  # not in the enum
            source=Source.RULE,
            suggested_action="n/a",
        )


def test_unknown_field_is_rejected():
    # extra="forbid" catches an LLM inventing keys.
    with pytest.raises(ValidationError):
        Finding(
            record_id="X",
            reason_code=ReasonCode.INVALID_VALUE,
            severity=Severity.LOW,
            source=Source.RULE,
            suggested_action="n/a",
            hallucinated_field="oops",  # type: ignore[call-arg]
        )


def test_health_report_serialises():
    report = HealthReport(
        batch_id="b1",
        row_count=1,
        batch_status=BatchStatus.PASS,
    )
    assert '"batch_status":"pass"' in report.model_dump_json()
