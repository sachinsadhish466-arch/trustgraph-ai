"""Separate Credit Default / Repayment Risk modeling module (isolated from Application Fraud).

Designed for Home Credit Default Risk (TARGET=1 repayment difficulty) or institutional
repayment tables without mixing fraud labels or protected personal characteristics.
"""

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.evaluation.metrics import compute_classification_metrics, tune_threshold_on_validation


CREDIT_DEFAULT_FEATURE_ALLOWLIST = [
    "amt_income_total",
    "amt_credit",
    "amt_annuity",
    "amt_goods_price",
    "credit_to_income_ratio",
    "annuity_to_income_ratio",
    "ext_source_1",
    "ext_source_2",
    "ext_source_3",
    "days_employed_abs",
]


def _num_col(df: pd.DataFrame, primary: str, alt: str | None, default: float) -> pd.Series:
    if primary in df.columns:
        raw = df[primary]
    elif alt and alt in df.columns:
        raw = df[alt]
    else:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(raw, errors="coerce").fillna(default)


def prepare_credit_default_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract non-protected repayment capacity features from credit application tables."""
    out = pd.DataFrame(index=df.index)
    inc = _num_col(df, "AMT_INCOME_TOTAL", "amt_income_total", 100000.0)
    cred = _num_col(df, "AMT_CREDIT", "amt_credit", 250000.0)
    ann = _num_col(df, "AMT_ANNUITY", "amt_annuity", 15000.0)
    goods = _num_col(df, "AMT_GOODS_PRICE", "amt_goods_price", 0.0)
    goods = goods.where(goods > 0, cred)

    out["amt_income_total"] = np.log1p(np.maximum(inc, 0.0))
    out["amt_credit"] = np.log1p(np.maximum(cred, 0.0))
    out["amt_annuity"] = np.log1p(np.maximum(ann, 0.0))
    out["amt_goods_price"] = np.log1p(np.maximum(goods, 0.0))
    out["credit_to_income_ratio"] = np.clip(cred / np.maximum(inc, 1.0), 0.0, 50.0)
    out["annuity_to_income_ratio"] = np.clip(ann / np.maximum(inc, 1.0), 0.0, 5.0)
    out["ext_source_1"] = _num_col(df, "EXT_SOURCE_1", None, 0.5)
    out["ext_source_2"] = _num_col(df, "EXT_SOURCE_2", None, 0.5)
    out["ext_source_3"] = _num_col(df, "EXT_SOURCE_3", None, 0.5)
    emp = _num_col(df, "DAYS_EMPLOYED", None, -1000.0)
    out["days_employed_abs"] = np.where(emp < 0, -emp, 0.0)
    return out[CREDIT_DEFAULT_FEATURE_ALLOWLIST]


def train_credit_default_model(df: pd.DataFrame, target_col: str = "TARGET") -> dict[str, Any]:
    """Train & evaluate a separate credit default classifier (60/20/20 split)."""
    X = prepare_credit_default_features(df)
    y = df[target_col].to_numpy(dtype=int)
    n = len(X)
    tr_end, va_end = int(n * 0.6), int(n * 0.8)

    clf = lgb.LGBMClassifier(n_estimators=150, num_leaves=23, class_weight="balanced", random_state=42, verbose=-1)
    clf.fit(X.iloc[:tr_end], y[:tr_end])
    p_val = clf.predict_proba(X.iloc[tr_end:va_end])[:, 1]
    thresh = tune_threshold_on_validation(y[tr_end:va_end], p_val)
    p_test = clf.predict_proba(X.iloc[va_end:])[:, 1]
    return compute_classification_metrics(y[va_end:], p_test, threshold=thresh)
