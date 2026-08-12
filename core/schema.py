"""Structured-output contract for DataSentinel.

Every issue the pipeline raises — whether from a deterministic rule, a
statistical baseline check, or the LLM — is expressed as a `Finding`.
A whole batch is summarised as a `HealthReport`.

Using fixed enums (not free-form strings) for severity, source, reason_code and
batch_status is deliberate:
  * it forces the LLM output into a known vocabulary (unreliable output fails
    validation and can be retried), and
  * it lets the evaluation step (Step 8) compute precision/recall per reason_code.
"""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class Severity(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Source(str, Enum):
    RULE = "rule"  # deterministic rule check
    STAT = "stat"  # statistical / baseline check
    LLM = "llm"    # LLM semantic check


class ReasonCode(str, Enum):
    # --- deterministic (rules layer) ---
    MISSING_REQUIRED_FIELD = "MISSING_REQUIRED_FIELD"
    INVALID_EMAIL_FORMAT = "INVALID_EMAIL_FORMAT"
    INVALID_VALUE = "INVALID_VALUE"        # negatives, unparseable dates, etc.
    DUPLICATE_ID = "DUPLICATE_ID"
    # --- statistical (baseline drift layer) ---
    DISTRIBUTION_DRIFT = "DISTRIBUTION_DRIFT"
    # --- semantic (LLM layer) ---
    PERSON_ORG_FIELD_MIXUP = "PERSON_ORG_FIELD_MIXUP"
    EMAIL_DOMAIN_MISMATCH = "EMAIL_DOMAIN_MISMATCH"
    CONSENT_CONFLICT = "CONSENT_CONFLICT"
    SEGMENT_MISMATCH = "SEGMENT_MISMATCH"
    FIELD_MAPPING_ERROR = "FIELD_MAPPING_ERROR"


class BatchStatus(str, Enum):
    PASS = "pass"      # safe to deliver
    REVIEW = "review"  # needs a human look
    BLOCK = "block"    # do not deliver


class Finding(BaseModel):
    """A single data-quality issue on one record."""

    # extra="forbid": reject unknown keys — catches an LLM that invents fields.
    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(description="Identifier of the record this finding refers to.")
    reason_code: ReasonCode = Field(description="Issue category, from the fixed vocabulary.")
    severity: Severity = Field(description="high / medium / low.")
    source: Source = Field(description="Which layer raised it: rule / stat / llm.")
    evidence: list[str] = Field(
        default_factory=list,
        description="Short factual observations/quotes that justify the finding.",
    )
    suggested_action: str = Field(description="What a human should do about it.")


class HealthReport(BaseModel):
    """The result of checking one batch of records."""

    model_config = ConfigDict(extra="forbid")

    batch_id: str
    row_count: int
    metrics: dict[str, float] = Field(
        default_factory=dict,
        description="Computed batch metrics (e.g. null_rate, duplicate_rate).",
    )
    drift: dict[str, float] | None = Field(
        default=None,
        description="Metric deltas vs a baseline, if one was supplied.",
    )
    findings: list[Finding] = Field(default_factory=list)
    batch_status: BatchStatus = Field(description="Overall verdict: pass / review / block.")
    token_cost: int | None = Field(default=None, description="Total LLM tokens used, if any.")
    latency_ms: int | None = Field(default=None, description="Wall-clock time for the run.")
