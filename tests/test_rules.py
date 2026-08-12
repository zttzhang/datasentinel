"""The rules layer catches the hard errors and only those."""

import pandas as pd

from core.rules import run_rules
from core.schema import ReasonCode


def _codes(findings, record_id):
    return {f.reason_code for f in findings if f.record_id == record_id}


def test_rules_catch_hard_errors():
    df = pd.DataFrame(
        [
            # clean row — should raise nothing
            {"record_id": "R1", "customer_type": "person", "email": "a@b.com",
             "annual_revenue": None, "created_date": "2026-01-01"},
            # bad email
            {"record_id": "R2", "customer_type": "person", "email": "not-an-email",
             "annual_revenue": None, "created_date": "2026-01-01"},
            # missing email + negative revenue + bad date
            {"record_id": "R3", "customer_type": "organization", "email": None,
             "annual_revenue": "-5", "created_date": "not a date"},
            # duplicate id (with R1)
            {"record_id": "R1", "customer_type": "person", "email": "c@d.com",
             "annual_revenue": None, "created_date": "2026-01-02"},
        ]
    )
    findings = run_rules(df)

    assert _codes(findings, "R1") == {ReasonCode.DUPLICATE_ID}
    assert ReasonCode.INVALID_EMAIL_FORMAT in _codes(findings, "R2")
    r3 = _codes(findings, "R3")
    assert ReasonCode.MISSING_REQUIRED_FIELD in r3
    assert ReasonCode.INVALID_VALUE in r3  # covers both negative revenue and bad date


def test_clean_row_has_no_findings():
    df = pd.DataFrame(
        [{"record_id": "R1", "customer_type": "person", "email": "a@b.com",
          "annual_revenue": "1000", "created_date": "2026-01-01"}]
    )
    assert run_rules(df) == []
