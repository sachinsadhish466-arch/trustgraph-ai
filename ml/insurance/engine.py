"""Domain-isolated Insurance Claims ML evaluation and inference wrappers."""

from typing import Any

import pandas as pd

from ml.features.insurance import compute_insurance_features_batch
from ml.inference.predictor import score_with_fusion


def extract_insurance_batch_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate causal insurance claim, duplicate-document, and cluster features."""
    return compute_insurance_features_batch(df)


def assess_insurance_risk(
    *,
    features: dict[str, float],
    graph_indicators: list[dict[str, Any]],
    artifact_path: str | None = None,
    task_name: str = "insurance_fraud",
) -> dict[str, Any]:
    """Run calibrated Insurance claim risk fusion."""
    return score_with_fusion(
        task_name=task_name,
        domain="insurance",
        features=features,
        graph_indicators=graph_indicators,
        artifact_path=artifact_path,
    )
