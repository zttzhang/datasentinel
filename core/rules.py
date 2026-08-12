"""Layer ① — deterministic rule checks.

These are cheap, certain, and never call an LLM. They catch the "hard" errors a
regex or a comparison can prove: missing required fields, malformed emails,
impossible values, unparseable dates, and duplicate IDs.

Everything here returns a `Finding` with `source=RULE`. Anything that needs
judgement (does this *read* wrong?) is deliberately left to the LLM layer.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

from .schema import Finding, ReasonCode, Severity, Source

# Fields a record cannot be delivered without.
REQUIRED_FIELDS = ["record_id", "customer_type", "email"]

# Pragmatic email shape check — not full RFC 5322, just enough to catch junk.
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Date formats we accept as parseable.
_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d")


def _is_blank(value) -> bool:
    """True for NaN/None or a string that is empty once trimmed."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return True
    if pd.isna(value):
        return True
    return isinstance(value, str) and value.strip() == ""


def _parse_date(value: str) -> bool:
    """Return True if `value` parses as a date in any accepted format."""
    text = value.strip()
    try:
        datetime.fromisoformat(text)
        return True
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            datetime.strptime(text, fmt)
            return True
        except ValueError:
            continue
    return False


def run_rules(df: pd.DataFrame) -> list[Finding]:
    """Run every deterministic check over `df` and return the findings."""
    findings: list[Finding] = []

    # --- duplicate record_id (one finding per duplicated id) ---
    id_col = df["record_id"]
    dup_mask = id_col.duplicated(keep=False) & id_col.notna()
    for rid in sorted({str(v) for v in id_col[dup_mask]}):
        count = int((id_col.astype(str) == rid).sum())
        findings.append(
            Finding(
                record_id=rid,
                reason_code=ReasonCode.DUPLICATE_ID,
                severity=Severity.MEDIUM,
                source=Source.RULE,
                evidence=[f"record_id '{rid}' appears {count} times in the batch"],
                suggested_action="De-duplicate; keep the single authoritative record.",
            )
        )

    # --- per-row checks ---
    for idx, row in df.iterrows():
        raw_id = row.get("record_id")
        rid = str(raw_id) if not _is_blank(raw_id) else f"row-{idx}"

        # required fields
        for col in REQUIRED_FIELDS:
            if _is_blank(row.get(col)):
                findings.append(
                    Finding(
                        record_id=rid,
                        reason_code=ReasonCode.MISSING_REQUIRED_FIELD,
                        severity=Severity.HIGH,
                        source=Source.RULE,
                        evidence=[f"required field '{col}' is empty"],
                        suggested_action=f"Populate '{col}' before delivery.",
                    )
                )

        # email format (skip if blank — that's already a missing-field finding)
        email = row.get("email")
        if not _is_blank(email) and not _EMAIL_RE.match(str(email).strip()):
            findings.append(
                Finding(
                    record_id=rid,
                    reason_code=ReasonCode.INVALID_EMAIL_FORMAT,
                    severity=Severity.HIGH,
                    source=Source.RULE,
                    evidence=[f"email: '{email}'"],
                    suggested_action="Correct the email address or drop the record.",
                )
            )

        # numeric sanity: revenue must not be negative
        revenue = row.get("annual_revenue")
        if not _is_blank(revenue):
            try:
                if float(str(revenue)) < 0:
                    findings.append(
                        Finding(
                            record_id=rid,
                            reason_code=ReasonCode.INVALID_VALUE,
                            severity=Severity.MEDIUM,
                            source=Source.RULE,
                            evidence=[f"annual_revenue: {revenue}"],
                            suggested_action="Investigate negative revenue (likely a sign/import error).",
                        )
                    )
            except (TypeError, ValueError):
                findings.append(
                    Finding(
                        record_id=rid,
                        reason_code=ReasonCode.INVALID_VALUE,
                        severity=Severity.MEDIUM,
                        source=Source.RULE,
                        evidence=[f"annual_revenue is not numeric: '{revenue}'"],
                        suggested_action="Coerce annual_revenue to a number or clear it.",
                    )
                )

        # dates must be parseable
        created = row.get("created_date")
        if not _is_blank(created) and not _parse_date(str(created)):
            findings.append(
                Finding(
                    record_id=rid,
                    reason_code=ReasonCode.INVALID_VALUE,
                    severity=Severity.MEDIUM,
                    source=Source.RULE,
                    evidence=[f"created_date: '{created}' is not a parseable date"],
                    suggested_action="Fix the date format (expected e.g. YYYY-MM-DD).",
                )
            )

    return findings
