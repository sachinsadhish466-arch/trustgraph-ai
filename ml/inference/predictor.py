"""Model inference, SHAP TreeExplainer attribution, and risk fusion engine."""

from pathlib import Path
import threading
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from backend.core.config import get_settings
from backend.core.logging import get_logger
from ml.rules import evaluate_rules

logger = get_logger(__name__)


class ModelBundleCache:
    """Thread-safe cache of loaded model artifacts with rollback reload support."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._bundles: dict[str, dict[str, Any]] = {}
        self._explainers: dict[str, shap.TreeExplainer] = {}

    def _find_latest_bundle_path(self, task_name: str) -> Path | None:
        artifacts_dir = Path(get_settings().ml_artifacts_dir)
        if not artifacts_dir.exists():
            return None
        candidates = sorted(artifacts_dir.glob(f"{task_name}_*.joblib"))
        return candidates[-1] if candidates else None

    def load_bundle(self, task_name: str, artifact_path: str | None = None) -> dict[str, Any]:
        with self._lock:
            target_path = Path(artifact_path) if artifact_path else self._find_latest_bundle_path(task_name)
            if target_path is None or not target_path.exists():
                raise FileNotFoundError(
                    f"Trained model artifact for '{task_name}' not found. Run 'python -m scripts.train_all' first."
                )
            cache_key = f"{task_name}:{target_path.resolve()}"
            if cache_key not in self._bundles:
                bundle = joblib.load(target_path)
                self._bundles[cache_key] = bundle
                self._explainers[cache_key] = shap.TreeExplainer(bundle["lgb_model"])
            return self._bundles[cache_key]

    def get_explainer(self, task_name: str, artifact_path: str | None = None) -> shap.TreeExplainer:
        with self._lock:
            target_path = Path(artifact_path) if artifact_path else self._find_latest_bundle_path(task_name)
            if target_path is None:
                raise FileNotFoundError(f"Model artifact for '{task_name}' not found")
            cache_key = f"{task_name}:{target_path.resolve()}"
            if cache_key not in self._explainers:
                self.load_bundle(task_name, str(target_path))
            return self._explainers[cache_key]

    def invalidate(self) -> None:
        with self._lock:
            self._bundles.clear()
            self._explainers.clear()


_bundle_cache = ModelBundleCache()


def get_bundle_cache() -> ModelBundleCache:
    return _bundle_cache


def score_with_fusion(
    *,
    task_name: str,
    domain: str,
    features: dict[str, float],
    graph_indicators: list[dict[str, Any]],
    artifact_path: str | None = None,
) -> dict[str, Any]:
    """Run supervised ML + calibrated probability + IsolationForest + Rules + SHAP explanation."""
    settings = get_settings()
    cache = get_bundle_cache()
    bundle = cache.load_bundle(task_name, artifact_path)
    explainer = cache.get_explainer(task_name, artifact_path)

    cols: list[str] = bundle["feature_columns"]
    row_df = pd.DataFrame([[float(features.get(c, 0.0)) for c in cols]], columns=cols)

    # Supervised models
    lgb_prob = float(bundle["lgb_model"].predict_proba(row_df)[0, 1])
    xgb_prob = float(bundle["xgb_model"].predict_proba(row_df)[0, 1])
    cal_lgb_prob = float(bundle["calibrator"].predict(np.asarray([lgb_prob]))[0])

    # Unsupervised anomaly score normalized to [0, 1]
    scaled = bundle["scaler"].transform(row_df)
    raw_iso = float(-bundle["iso_forest"].decision_function(scaled)[0])
    anomaly_score = float(np.clip((raw_iso - bundle["iso_min"]) / max(bundle["iso_span"], 1e-6), 0.0, 1.0))

    # Rule engine
    matched_rules, rule_score = evaluate_rules(features, domain)

    # Graph indicator boost (bounded, transparent)
    graph_boost = min(0.12 * len(graph_indicators), 0.30)

    # Calibrated hybrid probability & fused 0-100 risk score
    model_probability = float(np.clip(0.65 * cal_lgb_prob + 0.35 * xgb_prob, 0.0, 1.0))
    fused_01 = float(
        np.clip(
            0.55 * model_probability
            + 0.20 * rule_score
            + 0.15 * anomaly_score
            + 0.10 * min(graph_boost / 0.30, 1.0),
            0.0,
            1.0,
        )
    )
    risk_score = round(fused_01 * 100.0, 2)
    risk_band = settings.classify_risk_band(risk_score)

    # SHAP local explanation on LightGBM
    shap_vals = explainer.shap_values(row_df)
    if isinstance(shap_vals, list):
        sv = np.asarray(shap_vals[1][0], dtype=float)
    else:
        arr = np.asarray(shap_vals, dtype=float)
        sv = arr[0, :, 1] if arr.ndim == 3 else arr[0]

    contributions = sorted(
        [
            {
                "feature": col,
                "value": round(float(features.get(col, 0.0)), 4),
                "shap_impact": round(float(val), 4),
                "direction": "INCREASES_RISK" if val >= 0 else "DECREASES_RISK",
            }
            for col, val in zip(cols, sv)
        ],
        key=lambda x: abs(x["shap_impact"]),
        reverse=True,
    )

    top_drivers = contributions[:6]
    summary_parts = [
        f"{d['feature']}={d['value']} ({'+' if d['shap_impact'] >= 0 else ''}{d['shap_impact']} SHAP)"
        for d in top_drivers[:3]
    ]
    if matched_rules:
        summary_parts.append("Rules: " + ", ".join(r["name"] for r in matched_rules))
    if graph_indicators:
        summary_parts.append("Graph: " + ", ".join(g["indicator"] for g in graph_indicators))

    next_step_map = {
        "LOW": "Standard automated processing; monitor in periodic batch review.",
        "MEDIUM": "Queue for Analyst L1 review; verify beneficiary/document metadata before settlement.",
        "HIGH": "Create investigation case for Senior Investigator review; verify graph links and supporting evidence.",
        "CRITICAL": "Priority escalation to Senior Investigator & Compliance Reviewer for human-authorized hold/EDD decision.",
    }

    return {
        "risk_score": risk_score,
        "risk_band": risk_band,
        "model_probability": round(model_probability, 4),
        "anomaly_score": round(anomaly_score, 4),
        "matched_rules": matched_rules,
        "graph_risk_indicators": graph_indicators,
        "explanation": {
            "summary": " | ".join(summary_parts),
            "top_shap_features": top_drivers,
            "fusion_weights": {
                "calibrated_ml": 0.55,
                "rules_engine": 0.20,
                "isolation_forest_anomaly": 0.15,
                "graph_signals": 0.10,
            },
            "governance_note": "Risk indicators require authorized human review; no automated financial action is taken.",
        },
        "model_version": f"{task_name}-{bundle['version']}",
        "recommended_next_step": next_step_map[risk_band],
    }
