"""Layer ② — statistical / baseline checks (data-distribution drift).

pandas does the maths here, not the LLM. We compute simple, defensible batch
metrics (null rates, duplicate rate) and, when a baseline is supplied, flag any
metric that has moved more than a threshold. That is a concrete, reproducible
answer to "how do you know the data has drifted?" — no model opinion required.
"""

from __future__ import annotations

import pandas as pd

from .rules import _is_blank
from .schema import Finding, ReasonCode, Severity, Source

# A null-rate change of this much (absolute) vs baseline is worth flagging.
DEFAULT_DRIFT_THRESHOLD = 0.15


def _blank_rate(series: pd.Series) -> float:
    """Fraction of values that are blank (NaN or empty string)."""
    if len(series) == 0:
        return 0.0
    return float(series.apply(_is_blank).mean())


def compute_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Per-batch metrics: row count, per-column null rate, duplicate rate."""
    metrics: dict[str, float] = {"row_count": float(len(df))}
    for col in df.columns:
        metrics[f"null_rate.{col}"] = round(_blank_rate(df[col]), 4)
    if "record_id" in df.columns and len(df):
        metrics["duplicate_rate"] = round(
            float(df["record_id"].duplicated(keep=False).mean()), 4
        )
    return metrics


def detect_drift(
    batch_metrics: dict[str, float],
    baseline_metrics: dict[str, float],
    threshold: float = DEFAULT_DRIFT_THRESHOLD,
) -> tuple[dict[str, float], list[Finding]]:
    """Compare batch vs baseline null rates; return (drift_deltas, findings)."""
    drift: dict[str, float] = {}
    findings: list[Finding] = []

    for key, batch_val in batch_metrics.items():
        if not key.startswith("null_rate.") or key not in baseline_metrics:
            continue
        base_val = baseline_metrics[key]
        delta = batch_val - base_val
        if abs(delta) >= threshold:
            drift[key] = round(delta, 4)
            column = key.split(".", 1)[1]
            findings.append(
                Finding(
                    record_id="__batch__",
                    reason_code=ReasonCode.DISTRIBUTION_DRIFT,
                    severity=Severity.MEDIUM,
                    source=Source.STAT,
                    evidence=[
                        f"{key}: baseline {base_val:.2f} -> batch {batch_val:.2f} "
                        f"(delta {delta:+.2f})"
                    ],
                    suggested_action=(
                        f"Investigate why '{column}' completeness shifted vs baseline "
                        "(source-system change, mapping error, or a bad export)."
                    ),
                )
            )

    return drift, findings
