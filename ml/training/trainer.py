"""Unified multi-model training, calibration, ablation, MLflow logging, and promotion gate pipeline."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from backend.core.config import get_settings
from backend.core.logging import get_logger
from database.seed.generators import (
    generate_banking_dataset,
    generate_insurance_claims_dataset,
    generate_lending_dataset,
)
from ml.evaluation.metrics import (
    check_promotion_gate,
    compute_classification_metrics,
    tune_threshold_on_validation,
)
from ml.features.banking import BANKING_FEATURE_COLUMNS, compute_banking_features_batch
from ml.features.insurance import INSURANCE_FEATURE_COLUMNS, compute_insurance_features_batch
from ml.features.lending import LENDING_FEATURE_COLUMNS, compute_lending_features_batch
from ml.rules import rules_only_predict_proba

logger = get_logger(__name__)

# Subset of features without graph-derived signals for ablation comparison
TABULAR_ONLY_COLUMNS = {
    "banking": [
        "log_amount",
        "amount_vs_sender_avg",
        "tx_count_1h",
        "tx_count_24h",
        "amount_sum_1h",
        "amount_sum_24h",
        "time_since_last_tx_hours",
        "is_dormant_reactivation",
        "is_night_hour",
        "beneficiary_age",
        "is_new_beneficiary",
        "is_first_time_pair",
        "is_upi_or_imps",
    ],
    "insurance": [
        "log_claim_amount",
        "amount_vs_type_baseline",
        "days_policy_to_incident",
        "days_incident_to_submission",
        "is_early_claim",
        "doc_hash_reuse_count",
        "claimant_prior_claims",
        "policy_prior_claims",
        "num_supporting_docs",
    ],
    "lending": [
        "log_requested_amount",
        "income_band_ordinal",
        "amount_to_income_limit_ratio",
        "applicant_prior_apps_48h",
        "applicant_total_prior_apps",
        "doc_hash_reuse_count",
        "has_introducer",
        "num_documents",
    ],
}


def _chronological_split(X: pd.DataFrame, y: np.ndarray, train_frac: float = 0.6, val_frac: float = 0.2):
    n = len(X)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return (
        X.iloc[:train_end].copy(),
        y[:train_end].copy(),
        X.iloc[train_end:val_end].copy(),
        y[train_end:val_end].copy(),
        X.iloc[val_end:].copy(),
        y[val_end:].copy(),
    )


def _train_and_compare_task(
    *,
    task_name: str,
    domain: str,
    X: pd.DataFrame,
    y: np.ndarray,
    version: str,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Train LogisticRegression, RandomForest, XGBoost, LightGBM, IsolationForest & Hybrid calibrated model."""
    X_train, y_train, X_val, y_val, X_test, y_test = _chronological_split(X, y)

    pos_count = max(int(np.sum(y_train == 1)), 1)
    neg_count = max(int(np.sum(y_train == 0)), 1)
    scale_pos = float(neg_count / pos_count)

    # 1. Rules-only baseline
    val_rules = rules_only_predict_proba(X_val, domain)
    test_rules = rules_only_predict_proba(X_test, domain)
    rules_thresh = tune_threshold_on_validation(y_val, val_rules)
    rules_metrics = compute_classification_metrics(y_test, test_rules, threshold=rules_thresh)

    # 2. Logistic Regression (scaled) with C tuned on validation
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)

    best_lr, best_lr_f1, best_lr_prob_val = None, -1.0, None
    for c_val in [0.1, 1.0, 5.0]:
        lr = LogisticRegression(C=c_val, class_weight="balanced", max_iter=500, random_state=42)
        lr.fit(X_train_sc, y_train)
        p_val = lr.predict_proba(X_val_sc)[:, 1]
        t = tune_threshold_on_validation(y_val, p_val)
        m = compute_classification_metrics(y_val, p_val, threshold=t)
        if m["f1_score"] > best_lr_f1:
            best_lr_f1 = m["f1_score"]
            best_lr = lr
            best_lr_prob_val = p_val
    lr_thresh = tune_threshold_on_validation(y_val, best_lr_prob_val)
    lr_metrics = compute_classification_metrics(y_test, best_lr.predict_proba(X_test_sc)[:, 1], threshold=lr_thresh)

    # 3. Random Forest
    best_rf, best_rf_f1, best_rf_prob_val = None, -1.0, None
    for depth in [8, 12]:
        rf = RandomForestClassifier(
            n_estimators=180,
            max_depth=depth,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        p_val = rf.predict_proba(X_val)[:, 1]
        t = tune_threshold_on_validation(y_val, p_val)
        m = compute_classification_metrics(y_val, p_val, threshold=t)
        if m["f1_score"] > best_rf_f1:
            best_rf_f1 = m["f1_score"]
            best_rf = rf
            best_rf_prob_val = p_val
    rf_thresh = tune_threshold_on_validation(y_val, best_rf_prob_val)
    rf_metrics = compute_classification_metrics(y_test, best_rf.predict_proba(X_test)[:, 1], threshold=rf_thresh)

    # 4. XGBoost
    best_xgb, best_xgb_f1, best_xgb_prob_val = None, -1.0, None
    for depth in [4, 6]:
        xgb_clf = xgb.XGBClassifier(
            n_estimators=180,
            max_depth=depth,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=42,
            n_jobs=4,
        )
        xgb_clf.fit(X_train, y_train)
        p_val = xgb_clf.predict_proba(X_val)[:, 1]
        t = tune_threshold_on_validation(y_val, p_val)
        m = compute_classification_metrics(y_val, p_val, threshold=t)
        if m["f1_score"] > best_xgb_f1:
            best_xgb_f1 = m["f1_score"]
            best_xgb = xgb_clf
            best_xgb_prob_val = p_val
    xgb_thresh = tune_threshold_on_validation(y_val, best_xgb_prob_val)
    xgb_metrics = compute_classification_metrics(y_test, best_xgb.predict_proba(X_test)[:, 1], threshold=xgb_thresh)

    # 5. LightGBM (with tabular-only ablation comparison)
    best_lgb, best_lgb_f1, best_lgb_prob_val = None, -1.0, None
    for leaves in [23, 31]:
        lgb_clf = lgb.LGBMClassifier(
            n_estimators=220,
            num_leaves=leaves,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
        lgb_clf.fit(X_train, y_train)
        p_val = lgb_clf.predict_proba(X_val)[:, 1]
        t = tune_threshold_on_validation(y_val, p_val)
        m = compute_classification_metrics(y_val, p_val, threshold=t)
        if m["f1_score"] > best_lgb_f1:
            best_lgb_f1 = m["f1_score"]
            best_lgb = lgb_clf
            best_lgb_prob_val = p_val
    lgb_thresh = tune_threshold_on_validation(y_val, best_lgb_prob_val)
    lgb_test_prob = best_lgb.predict_proba(X_test)[:, 1]
    lgb_metrics = compute_classification_metrics(y_test, lgb_test_prob, threshold=lgb_thresh)

    # Ablation: LightGBM on tabular-only features (no graph signals)
    tab_cols = [c for c in TABULAR_ONLY_COLUMNS.get(domain, list(X.columns)) if c in X.columns]
    lgb_tab = lgb.LGBMClassifier(
        n_estimators=180,
        num_leaves=23,
        learning_rate=0.06,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    lgb_tab.fit(X_train[tab_cols], y_train)
    tab_val_prob = lgb_tab.predict_proba(X_val[tab_cols])[:, 1]
    tab_thresh = tune_threshold_on_validation(y_val, tab_val_prob)
    tab_only_metrics = compute_classification_metrics(
        y_test, lgb_tab.predict_proba(X_test[tab_cols])[:, 1], threshold=tab_thresh
    )

    # 6. Isolation Forest (fit on legitimate training rows only; bounds strictly from train)
    X_train_legit = X_train_sc[y_train == 0]
    iso = IsolationForest(n_estimators=150, contamination=0.12, random_state=42)
    iso.fit(X_train_legit if len(X_train_legit) >= 50 else X_train_sc)
    raw_iso_train = -iso.decision_function(X_train_sc)
    raw_iso_val = -iso.decision_function(X_val_sc)
    raw_iso_test = -iso.decision_function(X_test_sc)
    iso_min = float(np.percentile(raw_iso_train, 2))
    iso_max = float(np.percentile(raw_iso_train, 98))
    iso_span = max(iso_max - iso_min, 1e-6)
    iso_val_norm = np.clip((raw_iso_val - iso_min) / iso_span, 0.0, 1.0)
    iso_test_norm = np.clip((raw_iso_test - iso_min) / iso_span, 0.0, 1.0)

    # 7. Hybrid Graph + Calibrated ML + Anomaly + Rules Ensemble (tuned on validation only)
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(best_lgb_prob_val, y_val)

    cal_val = calibrator.predict(best_lgb_prob_val)
    cal_test = calibrator.predict(lgb_test_prob)
    xgb_val_p = best_xgb.predict_proba(X_val)[:, 1]
    xgb_test_p = best_xgb.predict_proba(X_test)[:, 1]

    hybrid_val_prob = np.clip(0.60 * cal_val + 0.25 * xgb_val_p + 0.10 * val_rules + 0.05 * iso_val_norm, 0.0, 1.0)
    hybrid_test_prob = np.clip(0.60 * cal_test + 0.25 * xgb_test_p + 0.10 * test_rules + 0.05 * iso_test_norm, 0.0, 1.0)

    hybrid_thresh = tune_threshold_on_validation(y_val, hybrid_val_prob)
    hybrid_metrics = compute_classification_metrics(y_test, hybrid_test_prob, threshold=hybrid_thresh)

    # Global feature importance (LightGBM gain-based + SHAP sample)
    importances = sorted(
        [
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in zip(X.columns, best_lgb.feature_importances_)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    gate_passed, gate_reasons = check_promotion_gate(hybrid_metrics)

    # Save artifact bundle
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = artifacts_dir / f"{task_name}_{version}.joblib"
    bundle = {
        "task_name": task_name,
        "domain": domain,
        "version": version,
        "feature_columns": list(X.columns),
        "lgb_model": best_lgb,
        "xgb_model": best_xgb,
        "rf_model": best_rf,
        "lr_model": best_lr,
        "scaler": scaler,
        "iso_forest": iso,
        "iso_min": iso_min,
        "iso_span": iso_span,
        "calibrator": calibrator,
        "threshold": hybrid_thresh,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, bundle_path)

    # Optional MLflow logging (safe fallback if MLflow server not started)
    mlflow_run_id = None
    try:
        import mlflow

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(f"trustgraph-{domain}")
        with mlflow.start_run(run_name=f"{task_name}-{version}") as run:
            mlflow.log_params({"task": task_name, "domain": domain, "version": version, "threshold": hybrid_thresh})
            mlflow.log_metrics({
                "test_accuracy": hybrid_metrics["accuracy"],
                "test_precision": hybrid_metrics["precision"],
                "test_recall": hybrid_metrics["recall"],
                "test_f1": hybrid_metrics["f1_score"],
                "test_roc_auc": hybrid_metrics["roc_auc"],
                "test_pr_auc": hybrid_metrics["pr_auc"],
                "test_brier_score": hybrid_metrics["brier_score"],
            })
            mlflow_run_id = run.info.run_id
    except Exception as exc:
        logger.warning(f"MLflow logging skipped for {task_name}: {exc}")

    return {
        "task_name": task_name,
        "domain": domain,
        "version": version,
        "artifact_path": str(bundle_path),
        "mlflow_run_id": mlflow_run_id,
        "promotion_gate_passed": gate_passed,
        "promotion_gate_reasons": gate_reasons,
        "split_sizes": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "comparisons": {
            "rules_only": rules_metrics,
            "logistic_regression": lr_metrics,
            "random_forest": rf_metrics,
            "xgboost": xgb_metrics,
            "lightgbm": lgb_metrics,
            "lightgbm_tabular_ablation": tab_only_metrics,
            "hybrid_graph_ml": hybrid_metrics,
        },
        "feature_importance": importances[:12],
    }


def train_all_models(version: str = "v1.0.0", seed: int = 42) -> dict[str, Any]:
    """Train and evaluate all 5 required tasks across Banking, Insurance, and Lending."""
    settings = get_settings()
    artifacts_dir = Path(settings.ml_artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}

    # 1 & 2: Banking Transaction Fraud + Money-Mule Identification
    bank_df = generate_banking_dataset(n_transactions=5000, seed=seed)
    bank_X = compute_banking_features_batch(bank_df)
    y_bank = bank_df["is_fraud_label"].to_numpy(dtype=int)
    results["banking_fraud"] = _train_and_compare_task(
        task_name="banking_fraud",
        domain="banking",
        X=bank_X,
        y=y_bank,
        version=version,
        artifacts_dir=artifacts_dir,
    )

    # Money-mule specific target (fan-in/out & circular layering patterns)
    y_mule = bank_df["fraud_pattern"].isin(["money_mule_fan_in_out", "circular_layering"]).astype(int).to_numpy()
    results["money_mule"] = _train_and_compare_task(
        task_name="money_mule",
        domain="banking",
        X=bank_X,
        y=y_mule,
        version=version,
        artifacts_dir=artifacts_dir,
    )

    # 3 & 4: Insurance Claim Fraud + Duplicate Claim Identification
    ins_df = generate_insurance_claims_dataset(n_claims=2600, seed=seed)
    ins_X = compute_insurance_features_batch(ins_df)
    y_ins = ins_df["is_fraud_label"].to_numpy(dtype=int)
    results["insurance_fraud"] = _train_and_compare_task(
        task_name="insurance_fraud",
        domain="insurance",
        X=ins_X,
        y=y_ins,
        version=version,
        artifacts_dir=artifacts_dir,
    )

    y_dup = ins_df["is_duplicate_label"].to_numpy(dtype=int)
    results["duplicate_claims"] = _train_and_compare_task(
        task_name="duplicate_claims",
        domain="insurance",
        X=ins_X,
        y=y_dup,
        version=version,
        artifacts_dir=artifacts_dir,
    )

    # 5: Lending Application Anomaly Detection
    loan_df = generate_lending_dataset(n_apps=2600, seed=seed)
    loan_X = compute_lending_features_batch(loan_df)
    y_loan = loan_df["is_anomaly_label"].to_numpy(dtype=int)
    results["lending_anomaly"] = _train_and_compare_task(
        task_name="lending_anomaly",
        domain="lending",
        X=loan_X,
        y=y_loan,
        version=version,
        artifacts_dir=artifacts_dir,
    )

    summary_path = artifacts_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
