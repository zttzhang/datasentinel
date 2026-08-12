"""Orchestration — run the three layers over a batch and produce a HealthReport.

Order matters and is deliberate:
  1. rules  (cheap, certain)         -> hard errors
  2. stats  (cheap, deterministic)   -> distribution drift vs a baseline
  3. LLM    (paid, only if enabled)  -> semantic issues on suspicious rows only

The batch verdict is conservative: any HIGH-severity finding blocks delivery;
any finding at all downgrades to REVIEW; a clean batch passes.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from .rules import run_rules
from .schema import BatchStatus, Finding, HealthReport, Severity
from .stats import compute_metrics, detect_drift


def decide_status(findings: list[Finding]) -> BatchStatus:
    """Conservative gate: HIGH -> block, any finding -> review, else pass."""
    severities = {f.severity for f in findings}
    if Severity.HIGH in severities:
        return BatchStatus.BLOCK
    if findings:
        return BatchStatus.REVIEW
    return BatchStatus.PASS


def run_pipeline(
    batch_path: str | Path,
    baseline_path: str | Path | None = None,
    use_llm: bool = True,
) -> HealthReport:
    """Run the full health check and return a validated HealthReport."""
    started = time.perf_counter()
    batch_path = Path(batch_path)
    df = pd.read_csv(batch_path, dtype=str, keep_default_na=True)

    findings: list[Finding] = []

    # ① rules
    findings.extend(run_rules(df))

    # ② stats + drift (only meaningful with a baseline)
    metrics = compute_metrics(df)
    drift: dict[str, float] | None = None
    if baseline_path is not None:
        baseline_df = pd.read_csv(baseline_path, dtype=str, keep_default_na=True)
        baseline_metrics = compute_metrics(baseline_df)
        drift, drift_findings = detect_drift(metrics, baseline_metrics)
        findings.extend(drift_findings)

    # ③ LLM semantic QA (optional — needs an API key)
    token_cost: int | None = None
    if use_llm:
        # Imported lazily so `--no-llm` runs (and tests) need no API key / network.
        from .ai_checks import run_ai_checks
        from .llm import LLMClient

        client = LLMClient()
        llm_findings, _ = run_ai_checks(df, client)
        findings.extend(llm_findings)
        token_cost = client.usage.total_tokens

    latency_ms = int((time.perf_counter() - started) * 1000)

    return HealthReport(
        batch_id=batch_path.stem,
        row_count=len(df),
        metrics=metrics,
        drift=drift,
        findings=findings,
        batch_status=decide_status(findings),
        token_cost=token_cost,
        latency_ms=latency_ms,
    )
