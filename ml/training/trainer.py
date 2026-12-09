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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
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


def _dormant_rule_signal(X: pd.DataFrame) -> np.ndarray:
    """Explicit causal dormancy reactivation signal using strictly pre-decision features."""
    is_dorm = X["is_dormant_reactivation"].to_numpy(dtype=float) >= 1.0
    high_val = X["log_amount"].to_numpy(dtype=float) >= float(np.log1p(22000.0))
    new_ben = X["is_new_beneficiary"].to_numpy(dtype=float) >= 1.0
    night = X["is_night_hour"].to_numpy(dtype=float) >= 1.0
    high_ratio = X["amount_vs_sender_avg"].to_numpy(dtype=float) >= 2.2
    score = np.zeros(len(X), dtype=float)
    score[is_dorm] = 0.55
    score[is_dorm & (high_val | high_ratio)] = 0.80
    score[is_dorm & (high_val | high_ratio) & (new_ben | night)] = 0.96
    return score


def _scenario_breakdown(y_true: np.ndarray, y_pred: np.ndarray, patterns: np.ndarray | None) -> dict[str, Any]:
    if patterns is None:
        return {}
    out: dict[str, Any] = {}
    for pat in sorted({str(p) for p in patterns}):
        mask = patterns == pat
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        pos = int((yt == 1).sum())
        out[pat] = {
            "count": cnt,
            "positives": pos,
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4) if pos > 0 else None,
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4) if int(yp.sum()) > 0 else 0.0,
            "false_positive_rate": round(float(((yp == 1) & (yt == 0)).sum() / max(int((yt == 0).sum()), 1)), 4),
        }
    return out


def _fit_and_evaluate_split_task(
    *,
    task_name: str,
    domain: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    version: str,
    artifacts_dir: Path,
    split_strategy: str = "chronological",
    test_patterns: np.ndarray | None = None,
) -> dict[str, Any]:
    """Train LogisticRegression, RandomForest, XGBoost, LightGBM, IsolationForest & Hybrid calibrated model."""
    min_thresh = 0.05 if task_name == "dormant_reactivation" else 0.20

    pos_count = max(int(np.sum(y_train == 1)), 1)
    neg_count = max(int(np.sum(y_train == 0)), 1)
    scale_pos = float(neg_count / pos_count)

    # 1. Rules-only baseline (or dormant-specific causal rule for dormant_reactivation)
    if task_name == "dormant_reactivation":
        val_rules = _dormant_rule_signal(X_val)
        test_rules = _dormant_rule_signal(X_test)
    else:
        val_rules = rules_only_predict_proba(X_val, domain)
        test_rules = rules_only_predict_proba(X_test, domain)
    rules_thresh = tune_threshold_on_validation(y_val, val_rules, min_thresh=min_thresh)
    rules_metrics = compute_classification_metrics(y_test, test_rules, threshold=rules_thresh)

    # 2. Logistic Regression (scaled strictly on train)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)

    best_lr, best_lr_f1, best_lr_prob_val = None, -1.0, None
    for c_val in [0.1, 1.0, 5.0]:
        lr = LogisticRegression(C=c_val, class_weight="balanced", max_iter=500, random_state=42)
        lr.fit(X_train_sc, y_train)
        p_val = lr.predict_proba(X_val_sc)[:, 1]
        t = tune_threshold_on_validation(y_val, p_val, min_thresh=min_thresh)
        m = compute_classification_metrics(y_val, p_val, threshold=t)
        if m["f1_score"] > best_lr_f1:
            best_lr_f1 = m["f1_score"]
            best_lr = lr
            best_lr_prob_val = p_val
    lr_thresh = tune_threshold_on_validation(y_val, best_lr_prob_val, min_thresh=min_thresh)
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
        t = tune_threshold_on_validation(y_val, p_val, min_thresh=min_thresh)
        m = compute_classification_metrics(y_val, p_val, threshold=t)
        if m["f1_score"] > best_rf_f1:
            best_rf_f1 = m["f1_score"]
            best_rf = rf
            best_rf_prob_val = p_val
    rf_thresh = tune_threshold_on_validation(y_val, best_rf_prob_val, min_thresh=min_thresh)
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
        t = tune_threshold_on_validation(y_val, p_val, min_thresh=min_thresh)
        m = compute_classification_metrics(y_val, p_val, threshold=t)
        if m["f1_score"] > best_xgb_f1:
            best_xgb_f1 = m["f1_score"]
            best_xgb = xgb_clf
            best_xgb_prob_val = p_val
    xgb_thresh = tune_threshold_on_validation(y_val, best_xgb_prob_val, min_thresh=min_thresh)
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
        t = tune_threshold_on_validation(y_val, p_val, min_thresh=min_thresh)
        m = compute_classification_metrics(y_val, p_val, threshold=t)
        if m["f1_score"] > best_lgb_f1:
            best_lgb_f1 = m["f1_score"]
            best_lgb = lgb_clf
            best_lgb_prob_val = p_val
    lgb_thresh = tune_threshold_on_validation(y_val, best_lgb_prob_val, min_thresh=min_thresh)
    lgb_test_prob = best_lgb.predict_proba(X_test)[:, 1]
    lgb_metrics = compute_classification_metrics(y_test, lgb_test_prob, threshold=lgb_thresh)

    # Ablation: LightGBM on tabular-only features (no graph signals)
    tab_cols = [c for c in TABULAR_ONLY_COLUMNS.get(domain, list(X_train.columns)) if c in X_train.columns]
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
    tab_thresh = tune_threshold_on_validation(y_val, tab_val_prob, min_thresh=min_thresh)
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

    if task_name == "dormant_reactivation":
        # Rule-assisted dormancy ensemble for calibrated stability on low-prevalence typology
        hybrid_val_prob = np.clip(0.45 * cal_val + 0.20 * xgb_val_p + 0.30 * val_rules + 0.05 * iso_val_norm, 0.0, 1.0)
        hybrid_test_prob = np.clip(0.45 * cal_test + 0.20 * xgb_test_p + 0.30 * test_rules + 0.05 * iso_test_norm, 0.0, 1.0)
    else:
        hybrid_val_prob = np.clip(0.60 * cal_val + 0.25 * xgb_val_p + 0.10 * val_rules + 0.05 * iso_val_norm, 0.0, 1.0)
        hybrid_test_prob = np.clip(0.60 * cal_test + 0.25 * xgb_test_p + 0.10 * test_rules + 0.05 * iso_test_norm, 0.0, 1.0)

    hybrid_thresh = tune_threshold_on_validation(y_val, hybrid_val_prob, min_thresh=min_thresh)
    hybrid_metrics = compute_classification_metrics(y_test, hybrid_test_prob, threshold=hybrid_thresh)

    scenario_metrics = _scenario_breakdown(
        y_test, (hybrid_test_prob >= hybrid_thresh).astype(int), test_patterns
    )

    importances = sorted(
        [
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in zip(X_train.columns, best_lgb.feature_importances_)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    gate_passed, gate_reasons = check_promotion_gate(hybrid_metrics)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = artifacts_dir / f"{task_name}_{version}.joblib"
    bundle = {
        "task_name": task_name,
        "domain": domain,
        "version": version,
        "split_strategy": split_strategy,
        "feature_columns": list(X_train.columns),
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

    mlflow_run_id = None
    try:
        import mlflow

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(f"trustgraph-{domain}")
        with mlflow.start_run(run_name=f"{task_name}-{version}") as run:
            mlflow.log_params({
                "task": task_name,
                "domain": domain,
                "version": version,
                "split_strategy": split_strategy,
                "threshold": hybrid_thresh,
            })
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
        "split_strategy": split_strategy,
        "artifact_path": str(bundle_path),
        "mlflow_run_id": mlflow_run_id,
        "promotion_gate_passed": gate_passed,
        "promotion_gate_reasons": gate_reasons,
        "split_sizes": {
            "train": len(X_train),
            "validation": len(X_val),
            "test": len(X_test),
            "test_positives": int(np.sum(y_test == 1)),
        },
        "comparisons": {
            "rules_only": rules_metrics,
            "logistic_regression": lr_metrics,
            "random_forest": rf_metrics,
            "xgboost": xgb_metrics,
            "lightgbm": lgb_metrics,
            "lightgbm_tabular_ablation": tab_only_metrics,
            "hybrid_graph_ml": hybrid_metrics,
        },
        "scenario_metrics": scenario_metrics,
        "feature_importance": importances[:12],
    }


def _train_and_compare_task(
    *,
    task_name: str,
    domain: str,
    X: pd.DataFrame,
    y: np.ndarray,
    version: str,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Chronological split wrapper retained for backward compatibility."""
    X_train, y_train, X_val, y_val, X_test, y_test = _chronological_split(X, y)
    return _fit_and_evaluate_split_task(
        task_name=task_name,
        domain=domain,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        version=version,
        artifacts_dir=artifacts_dir,
        split_strategy="chronological",
    )


def _load_frozen_splits(domain: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    base = Path("data") / "processed" / domain
    tr, va, te = base / "train.parquet", base / "validation.parquet", base / "test.parquet"
    if tr.exists() and va.exists() and te.exists():
        return pd.read_parquet(tr), pd.read_parquet(va), pd.read_parquet(te)
    return None


def train_all_models(
    version: str = "v2.0.0",
    seed: int = 42,
    use_frozen_splits: bool = True,
) -> dict[str, Any]:
    """Train and evaluate all vertical models using frozen joint-entity isolated v1 partitions when available."""
    settings = get_settings()
    artifacts_dir = Path(settings.ml_artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    # 1, 2 & 3: Banking Fraud, Money-Mule Identification, and Dormant Account Reactivation
    bank_frozen = _load_frozen_splits("banking") if use_frozen_splits else None
    if bank_frozen is not None:
        b_tr, b_va, b_te = bank_frozen
        b_X_tr = compute_banking_features_batch(b_tr)
        b_X_va = compute_banking_features_batch(b_va)
        b_X_te = compute_banking_features_batch(b_te)
        b_pat_te = b_te["fraud_pattern"].astype(str).to_numpy()
        split_tag = "phase1c_frozen_joint_entity_isolated_v1"
    else:
        bank_df = generate_banking_dataset(n_transactions=5000, seed=seed)
        n = len(bank_df)
        c1, c2 = int(n * 0.6), int(n * 0.8)
        b_tr, b_va, b_te = bank_df.iloc[:c1], bank_df.iloc[c1:c2], bank_df.iloc[c2:]
        b_X_tr = compute_banking_features_batch(b_tr)
        b_X_va = compute_banking_features_batch(b_va)
        b_X_te = compute_banking_features_batch(b_te)
        b_pat_te = b_te["fraud_pattern"].astype(str).to_numpy()
        split_tag = "chronological"

    results["banking_fraud"] = _fit_and_evaluate_split_task(
        task_name="banking_fraud",
        domain="banking",
        X_train=b_X_tr,
        y_train=b_tr["is_fraud_label"].to_numpy(dtype=int),
        X_val=b_X_va,
        y_val=b_va["is_fraud_label"].to_numpy(dtype=int),
        X_test=b_X_te,
        y_test=b_te["is_fraud_label"].to_numpy(dtype=int),
        version=version,
        artifacts_dir=artifacts_dir,
        split_strategy=split_tag,
        test_patterns=b_pat_te,
    )

    results["money_mule"] = _fit_and_evaluate_split_task(
        task_name="money_mule",
        domain="banking",
        X_train=b_X_tr,
        y_train=b_tr["fraud_pattern"].isin(["money_mule_fan_in_out", "circular_layering"]).astype(int).to_numpy(),
        X_val=b_X_va,
        y_val=b_va["fraud_pattern"].isin(["money_mule_fan_in_out", "circular_layering"]).astype(int).to_numpy(),
        X_test=b_X_te,
        y_test=b_te["fraud_pattern"].isin(["money_mule_fan_in_out", "circular_layering"]).astype(int).to_numpy(),
        version=version,
        artifacts_dir=artifacts_dir,
        split_strategy=split_tag,
        test_patterns=b_pat_te,
    )

    results["dormant_reactivation"] = _fit_and_evaluate_split_task(
        task_name="dormant_reactivation",
        domain="banking",
        X_train=b_X_tr,
        y_train=(b_tr["fraud_pattern"] == "dormant_reactivation").astype(int).to_numpy(),
        X_val=b_X_va,
        y_val=(b_va["fraud_pattern"] == "dormant_reactivation").astype(int).to_numpy(),
        X_test=b_X_te,
        y_test=(b_te["fraud_pattern"] == "dormant_reactivation").astype(int).to_numpy(),
        version=version,
        artifacts_dir=artifacts_dir,
        split_strategy=split_tag,
        test_patterns=b_pat_te,
    )

    # 4 & 5: Insurance Claim Fraud & Duplicate Claims Identification
    ins_frozen = _load_frozen_splits("insurance") if use_frozen_splits else None
    if ins_frozen is not None:
        i_tr, i_va, i_te = ins_frozen
        i_split_tag = "phase1c_frozen_joint_entity_isolated_v1"
    else:
        ins_df = generate_insurance_claims_dataset(n_claims=2600, seed=seed)
        n = len(ins_df)
        c1, c2 = int(n * 0.6), int(n * 0.8)
        i_tr, i_va, i_te = ins_df.iloc[:c1], ins_df.iloc[c1:c2], ins_df.iloc[c2:]
        i_split_tag = "chronological"

    i_X_tr = compute_insurance_features_batch(i_tr)
    i_X_va = compute_insurance_features_batch(i_va)
    i_X_te = compute_insurance_features_batch(i_te)
    i_pat_te = i_te["fraud_pattern"].astype(str).to_numpy()

    results["insurance_fraud"] = _fit_and_evaluate_split_task(
        task_name="insurance_fraud",
        domain="insurance",
        X_train=i_X_tr,
        y_train=i_tr["is_fraud_label"].to_numpy(dtype=int),
        X_val=i_X_va,
        y_val=i_va["is_fraud_label"].to_numpy(dtype=int),
        X_test=i_X_te,
        y_test=i_te["is_fraud_label"].to_numpy(dtype=int),
        version=version,
        artifacts_dir=artifacts_dir,
        split_strategy=i_split_tag,
        test_patterns=i_pat_te,
    )

    results["duplicate_claims"] = _fit_and_evaluate_split_task(
        task_name="duplicate_claims",
        domain="insurance",
        X_train=i_X_tr,
        y_train=i_tr["is_duplicate_label"].to_numpy(dtype=int),
        X_val=i_X_va,
        y_val=i_va["is_duplicate_label"].to_numpy(dtype=int),
        X_test=i_X_te,
        y_test=i_te["is_duplicate_label"].to_numpy(dtype=int),
        version=version,
        artifacts_dir=artifacts_dir,
        split_strategy=i_split_tag,
        test_patterns=i_pat_te,
    )

    # 6: Lending Application Anomaly Detection
    loan_frozen = _load_frozen_splits("lending") if use_frozen_splits else None
    if loan_frozen is not None:
        l_tr, l_va, l_te = loan_frozen
        l_split_tag = "phase1c_frozen_joint_entity_isolated_v1"
    else:
        loan_df = generate_lending_dataset(n_apps=2600, seed=seed)
        n = len(loan_df)
        c1, c2 = int(n * 0.6), int(n * 0.8)
        l_tr, l_va, l_te = loan_df.iloc[:c1], loan_df.iloc[c1:c2], loan_df.iloc[c2:]
        l_split_tag = "chronological"

    l_X_tr = compute_lending_features_batch(l_tr)
    l_X_va = compute_lending_features_batch(l_va)
    l_X_te = compute_lending_features_batch(l_te)
    l_pat_te = l_te["anomaly_pattern"].astype(str).to_numpy()

    results["lending_anomaly"] = _fit_and_evaluate_split_task(
        task_name="lending_anomaly",
        domain="lending",
        X_train=l_X_tr,
        y_train=l_tr["is_anomaly_label"].to_numpy(dtype=int),
        X_val=l_X_va,
        y_val=l_va["is_anomaly_label"].to_numpy(dtype=int),
        X_test=l_X_te,
        y_test=l_te["is_anomaly_label"].to_numpy(dtype=int),
        version=version,
        artifacts_dir=artifacts_dir,
        split_strategy=l_split_tag,
        test_patterns=l_pat_te,
    )

    # 7: Hard Overlapping Banking Benchmark (strict promotion gate check without threshold weakening)
    hb_frozen = _load_frozen_splits("hard_banking") if use_frozen_splits else None
    if hb_frozen is not None:
        hb_tr, hb_va, hb_te = hb_frozen
        hb_X_tr = compute_banking_features_batch(hb_tr)
        hb_X_va = compute_banking_features_batch(hb_va)
        hb_X_te = compute_banking_features_batch(hb_te)
        results["hard_banking_fraud"] = _fit_and_evaluate_split_task(
            task_name="hard_banking_fraud",
            domain="banking",
            X_train=hb_X_tr,
            y_train=hb_tr["is_fraud_label"].to_numpy(dtype=int),
            X_val=hb_X_va,
            y_val=hb_va["is_fraud_label"].to_numpy(dtype=int),
            X_test=hb_X_te,
            y_test=hb_te["is_fraud_label"].to_numpy(dtype=int),
            version=version,
            artifacts_dir=artifacts_dir,
            split_strategy="phase1c_frozen_joint_entity_isolated_v1",
            test_patterns=hb_te["fraud_pattern"].astype(str).to_numpy(),
        )

    summary_path = artifacts_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if version != "v1.0.0":
        (artifacts_dir / f"evaluation_summary_{version}.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
    return results
