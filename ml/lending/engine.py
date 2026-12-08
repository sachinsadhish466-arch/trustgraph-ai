"""Domain-isolated Lending & NBFC Risk ML wrappers with fairness governance."""

from typing import Any

import pandas as pd

from ml.features.lending import LENDING_FEATURE_COLUMNS, compute_lending_features_batch
from ml.inference.predictor import score_with_fusion

PROTECTED_ATTRIBUTES = frozenset(
    {"gender", "sex", "race", "religion", "caste", "ethnicity", "marital_status", "nationality", "age", "customer_age"}
)


def verify_fairness_governance(columns: list[str] | None = None) -> bool:
    """Verify no protected personal attributes are present in lending model features."""
    cols = set(c.lower() for c in (columns or LENDING_FEATURE_COLUMNS))
    return len(cols.intersection(PROTECTED_ATTRIBUTES)) == 0


def extract_lending_batch_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate causal lending application features free of protected attributes."""
    if not verify_fairness_governance():
        raise ValueError("Fairness governance violation: protected attribute detected in lending feature schema")
    return compute_lending_features_batch(df)


def assess_lending_risk(
    *,
    features: dict[str, float],
    graph_indicators: list[dict[str, Any]],
    artifact_path: str | None = None,
) -> dict[str, Any]:
    """Run calibrated Lending application anomaly risk fusion."""
    return score_with_fusion(
        task_name="lending_anomaly",
        domain="lending",
        features=features,
        graph_indicators=graph_indicators,
        artifact_path=artifact_path,
    )
