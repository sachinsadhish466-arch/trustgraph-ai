"""Model registry persistence, approval gating, and rollback service."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.domain.models import ModelRegistryRecord
from backend.repositories.platform import record_audit_log
from ml.inference.predictor import get_bundle_cache


def register_trained_models(db: Session, training_results: dict[str, Any], actor_email: str = "system@trustgraph.ai") -> list[ModelRegistryRecord]:
    """Persist trained model evaluations into the Model Registry and auto-approve only if gate passes."""
    created: list[ModelRegistryRecord] = []
    for task_name, info in training_results.items():
        domain = info["domain"]
        version = info["version"]
        gate_passed = bool(info["promotion_gate_passed"])
        hybrid_metrics = info["comparisons"]["hybrid_graph_ml"]

        existing = (
            db.query(ModelRegistryRecord)
            .filter(ModelRegistryRecord.model_name == task_name, ModelRegistryRecord.version == version)
            .first()
        )
        if existing:
            existing.metrics = info
            existing.artifact_path = info["artifact_path"]
            existing.mlflow_run_id = info.get("mlflow_run_id")
            existing.promotion_gate_passed = gate_passed
            created.append(existing)
            continue

        stage = "APPROVED" if gate_passed else "REJECTED"
        if stage == "APPROVED":
            # Archive any previously approved model for this task
            prev_approved = (
                db.query(ModelRegistryRecord)
                .filter(ModelRegistryRecord.model_name == task_name, ModelRegistryRecord.stage == "APPROVED")
                .all()
            )
            for prev in prev_approved:
                prev.stage = "ARCHIVED"

        rec = ModelRegistryRecord(
            domain=domain,
            model_name=task_name,
            algorithm="Hybrid(LightGBM+XGBoost+IsolationForest+Graph+Rules)",
            version=version,
            stage=stage,
            metrics=info,
            artifact_path=info["artifact_path"],
            mlflow_run_id=info.get("mlflow_run_id"),
            promotion_gate_passed=gate_passed,
            approved_by=actor_email if stage == "APPROVED" else None,
            approved_at=datetime.now(timezone.utc) if stage == "APPROVED" else None,
        )
        db.add(rec)
        created.append(rec)
        logger_msg = f"Registered {task_name} {version} ({stage}, acc={hybrid_metrics.get('accuracy')})"
        _ = logger_msg

    db.commit()
    for rec in created:
        db.refresh(rec)
    get_bundle_cache().invalidate()
    return created


def promote_or_rollback_model(
    db: Session,
    *,
    model_id: str,
    target_stage: str,
    reason: str,
    actor_user_id: str,
    actor_email: str,
    actor_role: str,
    tenant_id: str,
) -> ModelRegistryRecord:
    """Promote or rollback a model version with strict acceptance gate enforcement."""
    model = db.query(ModelRegistryRecord).filter(ModelRegistryRecord.model_id == model_id).first()
    if not model:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model version not found")

    if target_stage == "APPROVED" and not model.promotion_gate_passed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Promotion blocked: model failed mandatory acceptance criteria (Accuracy > 85%, Precision/Recall/F1 >= 80%).",
        )

    previous_approved_version = None
    if target_stage == "APPROVED":
        current_approved = (
            db.query(ModelRegistryRecord)
            .filter(
                ModelRegistryRecord.model_name == model.model_name,
                ModelRegistryRecord.stage == "APPROVED",
                ModelRegistryRecord.model_id != model.model_id,
            )
            .all()
        )
        for cur in current_approved:
            previous_approved_version = cur.version
            cur.stage = "ARCHIVED"
        model.approved_by = actor_email
        model.approved_at = datetime.now(timezone.utc)
        if previous_approved_version:
            model.rollback_from_version = previous_approved_version

    model.stage = target_stage
    db.commit()
    db.refresh(model)
    get_bundle_cache().invalidate()

    record_audit_log(
        db,
        tenant_id=tenant_id,
        actor_user_id=actor_user_id,
        actor_email=actor_email,
        actor_role=actor_role,
        action=f"MODEL_{target_stage}",
        resource_type="model_registry",
        resource_id=model.model_id,
        details={
            "model_name": model.model_name,
            "version": model.version,
            "previous_approved_version": previous_approved_version,
            "reason": reason,
        },
    )
    return model


def sync_registry_from_summary(db: Session, artifact_dir: str | Path | None = None) -> list[ModelRegistryRecord]:
    """Populate model_registry from persisted evaluation summary artifacts when DB registry is empty."""
    if db.query(ModelRegistryRecord).count() > 0:
        return []

    base_dir = Path(artifact_dir) if artifact_dir is not None else Path(get_settings().model_artifact_dir)
    for filename in ("evaluation_summary_v2.0.0.json", "evaluation_summary.json"):
        summary_path = base_dir / filename
        if not summary_path.exists():
            continue
        raw = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not raw:
            continue
        normalized: dict[str, Any] = {}
        for task_name, info in raw.items():
            if not isinstance(info, dict) or "comparisons" not in info:
                continue
            item = dict(info)
            version = str(item.get("version") or "v2.0.0")
            candidate = base_dir / f"{task_name}_{version}.joblib"
            raw_art = str(item.get("artifact_path") or "").replace("\\", "/")
            if candidate.exists():
                item["artifact_path"] = candidate.as_posix()
            elif raw_art and Path(raw_art).exists():
                item["artifact_path"] = Path(raw_art).as_posix()
            else:
                continue
            normalized[task_name] = item
        if normalized:
            return register_trained_models(db, normalized)
    return []


def get_approved_model_artifact(db: Session, task_name: str) -> str | None:
    rec = (
        db.query(ModelRegistryRecord)
        .filter(ModelRegistryRecord.model_name == task_name, ModelRegistryRecord.stage == "APPROVED")
        .order_by(ModelRegistryRecord.created_at.desc())
        .first()
    )
    return rec.artifact_path if rec else None
