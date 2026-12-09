"""Train all 5 vertical models, enforce promotion gates, and register models in the DB."""

import json

from backend.core.database import SessionLocal, init_db
from ml.training.registry import register_trained_models
from ml.training.trainer import train_all_models


def main() -> None:
    init_db()
    results = train_all_models(version="v2.0.0", seed=42, use_frozen_splits=True)
    db = SessionLocal()
    try:
        registered = register_trained_models(db, results)
        summary = {}
        for task, info in results.items():
            hybrid = info["comparisons"]["hybrid_graph_ml"]
            summary[task] = {
                "gate_passed": info["promotion_gate_passed"],
                "gate_reasons": info["promotion_gate_reasons"],
                "accuracy": hybrid["accuracy"],
                "precision": hybrid["precision"],
                "recall": hybrid["recall"],
                "f1_score": hybrid["f1_score"],
                "roc_auc": hybrid["roc_auc"],
                "pr_auc": hybrid["pr_auc"],
                "brier_score": hybrid["brier_score"],
            }
        print(json.dumps(summary, indent=2))
        print(f"Registered {len(registered)} models in model_registry.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
