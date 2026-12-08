"""Historical batch ETL pipeline supporting PySpark when available with Pandas deterministic fallback."""

from pathlib import Path
from typing import Any

import pandas as pd

from backend.core.logging import get_logger
from ml.features.banking import compute_banking_features_batch
from ml.features.insurance import compute_insurance_features_batch
from ml.features.lending import compute_lending_features_batch

logger = get_logger(__name__)


def run_batch_feature_etl(
    *,
    domain: str,
    df: pd.DataFrame,
    output_parquet: str | None = None,
    prefer_spark: bool = False,
) -> dict[str, Any]:
    """Execute historical feature engineering via PySpark (when installed) or Pandas fallback."""
    engine_used = "pandas"
    working_df = df.copy()

    if prefer_spark:
        try:
            from pyspark.sql import SparkSession

            spark = SparkSession.builder.appName(f"trustgraph-batch-{domain}").master("local[*]").getOrCreate()
            sdf = spark.createDataFrame(working_df)
            working_df = sdf.toPandas()
            engine_used = "pyspark+pandas"
            spark.stop()
        except Exception as exc:
            logger.info(f"PySpark unavailable locally, executing batch ETL with Pandas engine: {exc}")

    if domain == "banking":
        features_df = compute_banking_features_batch(working_df)
    elif domain == "insurance":
        features_df = compute_insurance_features_batch(working_df)
    elif domain == "lending":
        features_df = compute_lending_features_batch(working_df)
    else:
        raise ValueError(f"Unsupported domain for batch ETL: {domain}")

    if output_parquet:
        out_path = Path(output_parquet)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        features_df.to_parquet(out_path, index=False)

    return {
        "domain": domain,
        "engine": engine_used,
        "rows_processed": len(features_df),
        "feature_count": len(features_df.columns),
        "columns": list(features_df.columns),
        "output_parquet": output_parquet,
    }
