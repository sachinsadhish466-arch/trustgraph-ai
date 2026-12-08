"""Repositories enforcing tenant isolation and audit recording."""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.core.logging import request_id_ctx
from backend.domain.models import (
    AuditLog,
    BankTransactionRecord,
    CaseNote,
    DataQualityReport,
    DeadLetterEvent,
    IdempotencyRecord,
    InsuranceClaimRecord,
    InvestigationCase,
    LoanApplicationRecord,
    ModelRegistryRecord,
    RiskAssessmentRecord,
)


def record_audit_log(
    db: Session,
    *,
    tenant_id: str,
    actor_user_id: str,
    actor_email: str,
    actor_role: str,
    action: str,
    resource_type: str,
    resource_id: str,
    details: dict[str, Any] | None = None,
    ip_address: str | None = None,
) -> AuditLog:
    entry = AuditLog(
        tenant_id=tenant_id,
        actor_user_id=actor_user_id,
        actor_email=actor_email,
        actor_role=actor_role,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        details=details or {},
        ip_address=ip_address,
        request_id=request_id_ctx.get(),
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def check_idempotency(
    db: Session,
    *,
    tenant_id: str,
    idempotency_key: str | None,
    endpoint: str,
) -> dict[str, Any] | None:
    if not idempotency_key:
        return None
    existing = (
        db.query(IdempotencyRecord)
        .filter(
            IdempotencyRecord.tenant_id == tenant_id,
            IdempotencyRecord.idempotency_key == idempotency_key,
            IdempotencyRecord.endpoint == endpoint,
        )
        .first()
    )
    return existing.response_json if existing else None


def save_idempotency(
    db: Session,
    *,
    tenant_id: str,
    idempotency_key: str | None,
    endpoint: str,
    response_json: dict[str, Any],
) -> None:
    if not idempotency_key:
        return
    rec = IdempotencyRecord(
        tenant_id=tenant_id,
        idempotency_key=idempotency_key,
        endpoint=endpoint,
        response_json=response_json,
    )
    db.add(rec)
    db.commit()


def record_dlq_event(
    db: Session,
    *,
    tenant_id: str,
    domain: str,
    source: str,
    raw_payload: dict[str, Any],
    error_message: str,
) -> DeadLetterEvent:
    dlq = DeadLetterEvent(
        tenant_id=tenant_id,
        domain=domain,
        source=source,
        raw_payload=raw_payload,
        error_message=error_message[:2000],
    )
    db.add(dlq)
    db.commit()
    db.refresh(dlq)
    return dlq


def get_assessment_by_id(
    db: Session,
    *,
    tenant_id: str,
    assessment_id: str,
) -> RiskAssessmentRecord | None:
    return (
        db.query(RiskAssessmentRecord)
        .filter(
            RiskAssessmentRecord.tenant_id == tenant_id,
            RiskAssessmentRecord.assessment_id == assessment_id,
        )
        .first()
    )


def list_cases(
    db: Session,
    *,
    tenant_id: str,
    domain: str | None = None,
    status: str | None = None,
    priority: str | None = None,
    limit: int = 100,
) -> list[InvestigationCase]:
    query = db.query(InvestigationCase).filter(InvestigationCase.tenant_id == tenant_id)
    if domain:
        query = query.filter(InvestigationCase.domain == domain)
    if status:
        query = query.filter(InvestigationCase.status == status)
    if priority:
        query = query.filter(InvestigationCase.priority == priority)
    return query.order_by(desc(InvestigationCase.risk_score), desc(InvestigationCase.created_at)).limit(limit).all()


def get_case_with_details(
    db: Session,
    *,
    tenant_id: str,
    case_id: str,
) -> tuple[InvestigationCase | None, RiskAssessmentRecord | None, list[CaseNote]]:
    case = (
        db.query(InvestigationCase)
        .filter(InvestigationCase.tenant_id == tenant_id, InvestigationCase.case_id == case_id)
        .first()
    )
    if not case:
        return None, None, []
    assessment = get_assessment_by_id(db, tenant_id=tenant_id, assessment_id=case.assessment_id)
    notes = (
        db.query(CaseNote)
        .filter(CaseNote.tenant_id == tenant_id, CaseNote.case_id == case.case_id)
        .order_by(CaseNote.created_at.asc())
        .all()
    )
    return case, assessment, notes


def list_recent_transactions(
    db: Session,
    *,
    tenant_id: str,
    account_token: str | None = None,
    limit: int = 100,
) -> list[BankTransactionRecord]:
    q = db.query(BankTransactionRecord).filter(BankTransactionRecord.tenant_id == tenant_id)
    if account_token:
        q = q.filter(
            (BankTransactionRecord.sender_account_token == account_token)
            | (BankTransactionRecord.receiver_account_token == account_token)
        )
    return q.order_by(desc(BankTransactionRecord.timestamp)).limit(limit).all()


def list_recent_claims(
    db: Session,
    *,
    tenant_id: str,
    provider_token: str | None = None,
    limit: int = 100,
) -> list[InsuranceClaimRecord]:
    q = db.query(InsuranceClaimRecord).filter(InsuranceClaimRecord.tenant_id == tenant_id)
    if provider_token:
        q = q.filter(InsuranceClaimRecord.provider_token == provider_token)
    return q.order_by(desc(InsuranceClaimRecord.submission_date)).limit(limit).all()


def list_recent_loans(
    db: Session,
    *,
    tenant_id: str,
    limit: int = 100,
) -> list[LoanApplicationRecord]:
    return (
        db.query(LoanApplicationRecord)
        .filter(LoanApplicationRecord.tenant_id == tenant_id)
        .order_by(desc(LoanApplicationRecord.application_timestamp))
        .limit(limit)
        .all()
    )


def list_models(db: Session, domain: str | None = None) -> list[ModelRegistryRecord]:
    q = db.query(ModelRegistryRecord)
    if domain:
        q = q.filter(ModelRegistryRecord.domain == domain)
    return q.order_by(desc(ModelRegistryRecord.created_at)).all()


def list_audit_logs(db: Session, *, tenant_id: str, limit: int = 150) -> list[AuditLog]:
    return (
        db.query(AuditLog)
        .filter(AuditLog.tenant_id == tenant_id)
        .order_by(desc(AuditLog.created_at))
        .limit(limit)
        .all()
    )


def list_data_quality_reports(db: Session, *, tenant_id: str, limit: int = 50) -> list[DataQualityReport]:
    return (
        db.query(DataQualityReport)
        .filter(DataQualityReport.tenant_id == tenant_id)
        .order_by(desc(DataQualityReport.created_at))
        .limit(limit)
        .all()
    )


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
