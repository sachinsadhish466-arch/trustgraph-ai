"""Domain-isolated Banking & Financial Crime ML evaluation and inference wrappers."""

from typing import Any

import pandas as pd

from ml.features.banking import compute_banking_features_batch
from ml.inference.predictor import score_with_fusion


def extract_banking_batch_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate causal banking behavioral and graph features for training or batch scoring."""
    return compute_banking_features_batch(df)


def assess_banking_risk(
    *,
    features: dict[str, float],
    graph_indicators: list[dict[str, Any]],
    artifact_path: str | None = None,
    task_name: str = "banking_fraud",
) -> dict[str, Any]:
    """Run calibrated Banking fraud or money-mule risk fusion."""
    return score_with_fusion(
        task_name=task_name,
        domain="banking",
        features=features,
        graph_indicators=graph_indicators,
        artifact_path=artifact_path,
    )
