"""Evidently-powered feature and prediction drift monitor with safe structured summary."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.features.banking import compute_banking_features_batch


def run_drift_analysis(reference_df: pd.DataFrame, current_df: pd.DataFrame, output_dir: str = "monitoring/reports") -> dict[str, Any]:
    """Compare reference vs current feature distributions using Evidently or statistical KS fallback."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ref_feat = compute_banking_features_batch(reference_df)
    cur_feat = compute_banking_features_batch(current_df)

    drift_detected = False
    drifted_columns: list[str] = []
    evidently_used = False

    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        snapshot = report.run(reference_data=ref_feat, current_data=cur_feat)
        report_file = out_path / "banking_drift_report.html"
        snapshot.save_html(str(report_file))
        evidently_used = True
    except Exception:
        # Fallback cleanly if Evidently version API differs
        evidently_used = False

    from scipy.stats import ks_2samp

    feature_stats: list[dict[str, Any]] = []
    for col in ref_feat.columns:
        stat, p_val = ks_2samp(ref_feat[col].to_numpy(), cur_feat[col].to_numpy())
        col_drift = bool(p_val < 0.01 and stat > 0.12)
        if col_drift:
            drift_detected = True
            drifted_columns.append(col)
        feature_stats.append(
            {
                "feature": col,
                "ks_statistic": round(float(stat), 4),
                "p_value": round(float(p_val), 6),
                "ref_mean": round(float(np.mean(ref_feat[col])), 4),
                "cur_mean": round(float(np.mean(cur_feat[col])), 4),
                "drift_detected": col_drift,
            }
        )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evidently_report_generated": evidently_used,
        "reference_rows": len(ref_feat),
        "current_rows": len(cur_feat),
        "overall_drift_detected": drift_detected,
        "drifted_feature_count": len(drifted_columns),
        "drifted_features": drifted_columns,
        "feature_drift": feature_stats,
    }
    (out_path / "drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
