"""The stats layer flags a null-rate shift beyond the threshold."""

import pandas as pd

from core.schema import ReasonCode
from core.stats import compute_metrics, detect_drift


def test_drift_detected_on_null_rate_shift():
    baseline = pd.DataFrame({"record_id": ["1", "2", "3", "4"],
                             "phone": ["a", "b", "c", "d"]})   # 0% null
    batch = pd.DataFrame({"record_id": ["5", "6", "7", "8"],
                          "phone": ["a", None, None, None]})    # 75% null

    drift, findings = detect_drift(compute_metrics(batch), compute_metrics(baseline))

    assert "null_rate.phone" in drift
    assert any(f.reason_code == ReasonCode.DISTRIBUTION_DRIFT for f in findings)


def test_no_drift_when_stable():
    df = pd.DataFrame({"record_id": ["1", "2"], "phone": ["a", "b"]})
    drift, findings = detect_drift(compute_metrics(df), compute_metrics(df))
    assert drift == {}
    assert findings == []
