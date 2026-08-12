"""Layer ③ — LLM semantic QA (only the suspicious records reach the model).

Cheap heuristics *nominate* records that might contain a semantic problem
(rules can't judge these — they read fine to a regex). The LLM is the
*adjudicator*: it confirms or rejects each candidate and classifies it into the
fixed semantic vocabulary. This keeps token spend proportional to the number of
genuinely-ambiguous rows, not the whole dataset.
"""

from __future__ import annotations

import json
import re

import pandas as pd
from pydantic import BaseModel, ConfigDict

from .llm import LLMClient
from .rules import _is_blank
from .schema import Finding, ReasonCode, Severity, Source

# The five semantic categories the LLM is allowed to use.
SEMANTIC_CODES = [
    ReasonCode.PERSON_ORG_FIELD_MIXUP,
    ReasonCode.EMAIL_DOMAIN_MISMATCH,
    ReasonCode.CONSENT_CONFLICT,
    ReasonCode.SEGMENT_MISMATCH,
    ReasonCode.FIELD_MAPPING_ERROR,
]

_COMPANY_RE = re.compile(
    r"\b(pty|ltd|llc|inc|corp|co|group|holdings|gmbh|freight|logistics|"
    r"systems|partners|industries|enterprises|solutions)\b",
    re.IGNORECASE,
)
_OPTOUT_RE = re.compile(
    r"do ?n[o']t contact|stop contact|remove (her|his|their|my)? ?details|"
    r"unsubscrib|opt[- ]?out|no longer|delete (my|her|his|their)",
    re.IGNORECASE,
)
_BUSINESS_SEGMENTS = {"enterprise", "smb"}
# Consent values that still permit marketing — an opt-out note against one of
# these is a genuine conflict. If consent already reflects the opt-out (e.g.
# "withdrawn"), the record is consistent and must not be nominated.
_CONSENT_ALLOWS = {"granted", "allowed", "yes", "true", "opt-in", "opted-in", "subscribed"}


# --- schema for the LLM's structured reply -------------------------------------
# The model returns everything a Finding needs except `source` (we pin that to
# LLM ourselves, so the model can't mislabel who raised the finding).
class _LLMFindingOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_id: str
    reason_code: ReasonCode
    severity: Severity
    evidence: list[str]
    suggested_action: str


class _LLMResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[_LLMFindingOut]


def _looks_like_url(value: str) -> bool:
    v = value.strip().lower()
    if " " in v.strip():
        return False
    return v.startswith(("http://", "https://", "www.")) or "." in v


def _domain(value: str) -> str:
    v = value.strip().lower()
    v = v.removeprefix("https://").removeprefix("http://").removeprefix("www.")
    return v.split("/")[0]


def _suspicion_hints(row: pd.Series) -> list[str]:
    """Heuristic reasons this row deserves a look from the LLM."""
    hints: list[str] = []
    ctype = str(row.get("customer_type") or "").strip().lower()
    first = str(row.get("first_name") or "")
    email = row.get("email")
    website = row.get("website")
    notes = row.get("notes")
    segment = str(row.get("campaign_segment") or "").strip().lower()
    consent = str(row.get("consent") or "").strip().lower()

    if ctype == "person" and _COMPANY_RE.search(first):
        hints.append("first_name looks like a company name")

    if not _is_blank(email) and not _is_blank(website) and _looks_like_url(str(website)):
        edom = str(email).split("@")[-1].strip().lower()
        wdom = _domain(str(website))
        if edom and wdom and edom not in wdom and wdom not in edom:
            hints.append(f"email domain '{edom}' differs from website domain '{wdom}'")

    # An opt-out note is only a conflict if consent STILL permits marketing.
    # If consent already reflects the opt-out (e.g. withdrawn), it's consistent.
    if (
        not _is_blank(notes)
        and _OPTOUT_RE.search(str(notes))
        and consent in _CONSENT_ALLOWS
    ):
        hints.append(
            f"notes mention an opt-out request but consent is still '{consent}'"
        )

    if not _is_blank(website) and not _looks_like_url(str(website)):
        hints.append("website field does not contain a URL (possible field mapping error)")

    if ctype == "person" and segment in _BUSINESS_SEGMENTS:
        hints.append(f"a person is tagged with a business segment '{segment}'")
    if ctype == "organization" and segment == "consumer":
        hints.append("an organization is tagged with the 'consumer' segment")

    return hints


def select_suspicious(df: pd.DataFrame) -> list[dict]:
    """Return the nominated records plus the hints that flagged them."""
    suspects: list[dict] = []
    for _, row in df.iterrows():
        hints = _suspicion_hints(row)
        if not hints:
            continue
        record = {k: (None if _is_blank(v) else v) for k, v in row.to_dict().items()}
        suspects.append({"record": record, "hints": hints})
    return suspects


_SYSTEM_PROMPT = (
    "You are a meticulous CRM data-quality auditor. You are given candidate "
    "records that automated heuristics flagged as possibly having a SEMANTIC "
    "problem — one that a simple rule cannot prove. Your job is to CONFIRM or "
    "REJECT each candidate and, when confirmed, classify it.\n\n"
    "Only report a finding when you are confident a genuine problem exists. If a "
    "flagged record is actually fine, do not report it.\n\n"
    "Use ONLY these reason_code values:\n"
    "- PERSON_ORG_FIELD_MIXUP: an organisation name placed in a person name field "
    "(or vice-versa).\n"
    "- EMAIL_DOMAIN_MISMATCH: the email domain is inconsistent with the "
    "organisation's website/name in a way that suggests a wrong or personal address.\n"
    "- CONSENT_CONFLICT: the notes indicate the contact opted out / asked not to "
    "be contacted, AND the consent value STILL permits marketing (e.g. granted, "
    "allowed). If the consent value already reflects the opt-out (e.g. withdrawn, "
    "revoked, unsubscribed), the record is CONSISTENT — do NOT flag it.\n"
    "- SEGMENT_MISMATCH: the campaign_segment contradicts the customer type or "
    "the record's description.\n"
    "- FIELD_MAPPING_ERROR: free text or a value sits in the wrong structured "
    "field.\n\n"
    "severity must be one of high/medium/low. evidence must quote the specific "
    "field values you relied on. Reply with ONLY a JSON object of the form "
    '{"findings": [{"record_id","reason_code","severity","evidence","suggested_action"}]}.'
)


def run_ai_checks(df: pd.DataFrame, client: LLMClient) -> tuple[list[Finding], int]:
    """Run semantic QA over suspicious rows. Returns (findings, n_suspects)."""
    suspects = select_suspicious(df)
    if not suspects:
        return [], 0

    user_payload = json.dumps({"candidates": suspects}, default=str, ensure_ascii=False)
    result = client.complete_validated(_SYSTEM_PROMPT, user_payload, _LLMResult)

    findings = [
        Finding(
            record_id=f.record_id,
            reason_code=f.reason_code,
            severity=f.severity,
            source=Source.LLM,
            evidence=f.evidence,
            suggested_action=f.suggested_action,
        )
        for f in result.findings
    ]
    return findings, len(suspects)
