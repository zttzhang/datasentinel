"""Streamlit report dashboard for DataSentinel.

Upload a CSV batch (or use the bundled sample), optionally supply a clean
baseline, toggle the LLM layer, and get a Pass/Review/Block verdict with a
filterable findings table, the drift metrics, token cost, and a JSON download.

Run:
  .venv/Scripts/python.exe -m streamlit run app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.pipeline import run_pipeline  # noqa: E402
from core.schema import BatchStatus  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_BATCH = PROJECT_ROOT / "sample_data" / "batch.csv"
SAMPLE_BASELINE = PROJECT_ROOT / "sample_data" / "baseline.csv"

_STATUS_STYLE = {
    BatchStatus.PASS: ("PASS — safe to deliver", "✅"),
    BatchStatus.REVIEW: ("REVIEW — needs a human look", "⚠️"),
    BatchStatus.BLOCK: ("BLOCK — do not deliver", "⛔"),
}

st.set_page_config(page_title="DataSentinel", page_icon="🛡️", layout="wide")
st.title("🛡️ DataSentinel — CRM data health check")
st.caption(
    "Rules + statistical baseline + LLM semantic QA → a validated, structured "
    "Pass / Review / Block report before you deliver a dataset."
)

with st.sidebar:
    st.header("Input")
    use_sample = st.checkbox("Use bundled sample data", value=True)
    use_llm = st.checkbox("Run LLM semantic layer (needs API key)", value=False)

    batch_file = baseline_file = None
    if not use_sample:
        batch_file = st.file_uploader("Batch CSV (required)", type="csv")
        baseline_file = st.file_uploader("Baseline CSV (optional)", type="csv")

    run = st.button("Run health check", type="primary")


def _to_temp(uploaded) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    tmp.write(uploaded.getvalue())
    tmp.close()
    return tmp.name


if run:
    if use_sample:
        batch_path, baseline_path = str(SAMPLE_BATCH), str(SAMPLE_BASELINE)
    elif batch_file is None:
        st.error("Please upload a batch CSV (or tick 'Use bundled sample data').")
        st.stop()
    else:
        batch_path = _to_temp(batch_file)
        baseline_path = _to_temp(baseline_file) if baseline_file else None

    try:
        with st.spinner("Running checks..."):
            report = run_pipeline(batch_path, baseline_path=baseline_path, use_llm=use_llm)
    except Exception as exc:  # surface config/network errors cleanly in the UI
        st.error(f"Run failed: {exc}")
        st.stop()

    label, icon = _STATUS_STYLE[report.batch_status]
    st.subheader(f"{icon} {label}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", report.row_count)
    c2.metric("Findings", len(report.findings))
    c3.metric("Tokens", report.token_cost if report.token_cost is not None else "—")
    c4.metric("Latency (ms)", report.latency_ms)

    # --- findings table with filters ---
    st.markdown("### Findings")
    if report.findings:
        rows = [
            {
                "record_id": f.record_id,
                "source": f.source.value,
                "severity": f.severity.value,
                "reason_code": f.reason_code.value,
                "evidence": " | ".join(f.evidence),
                "suggested_action": f.suggested_action,
            }
            for f in report.findings
        ]
        fdf = pd.DataFrame(rows)

        col_a, col_b = st.columns(2)
        sources = col_a.multiselect("Filter by source", sorted(fdf["source"].unique()),
                                    default=list(sorted(fdf["source"].unique())))
        sevs = col_b.multiselect("Filter by severity", ["high", "medium", "low"],
                                 default=["high", "medium", "low"])
        view = fdf[fdf["source"].isin(sources) & fdf["severity"].isin(sevs)]
        st.dataframe(view, use_container_width=True, hide_index=True)
    else:
        st.success("No issues found — the batch is clean.")

    # --- drift ---
    if report.drift:
        st.markdown("### Distribution drift vs baseline")
        st.dataframe(
            pd.DataFrame(
                [{"metric": k, "delta": v} for k, v in report.drift.items()]
            ),
            use_container_width=True,
            hide_index=True,
        )

    # --- raw JSON + download ---
    st.markdown("### Structured JSON report")
    payload = report.model_dump_json(indent=2)
    st.download_button("Download report.json", payload, file_name="report.json",
                       mime="application/json")
    with st.expander("Show raw JSON"):
        st.code(payload, language="json")
else:
    st.info("Configure the input in the sidebar, then click **Run health check**.")
