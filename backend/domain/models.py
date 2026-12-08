"""SQLAlchemy ORM models with strict tenant isolation and auditability."""

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:16]}"


class Tenant(Base):
    __tablename__ = "tenants"

    tenant_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    industry: Mapped[str] = mapped_column(String(64), nullable=False, default="MULTI_VERTICAL")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    config_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("usr"))
    tenant_id: Mapped[str] = mapped_column(String(64), ForeignKey("tenants.tenant_id"), index=True, nullable=False)
    email: Mapped[str] = mapped_column(String(200), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(160), nullable=False)
    role: Mapped[str] = mapped_column(String(64), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class BankTransactionRecord(Base):
    __tablename__ = "bank_transactions"
    __table_args__ = (
        UniqueConstraint("tenant_id", "transaction_id", name="uq_bank_tx_tenant_txid"),
        Index("ix_bank_tx_tenant_ts", "tenant_id", "timestamp"),
        Index("ix_bank_tx_sender_ts", "tenant_id", "sender_account_token", "timestamp"),
        Index("ix_bank_tx_receiver_ts", "tenant_id", "receiver_account_token", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    transaction_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    schema_version: Mapped[str] = mapped_column(String(16), default="1.0", nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    sender_account_token: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    receiver_account_token: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    currency: Mapped[str] = mapped_column(String(8), default="INR", nullable=False)
    transaction_type: Mapped[str] = mapped_column(String(40), nullable=False)
    payment_channel: Mapped[str] = mapped_column(String(40), nullable=False)
    merchant_token: Mapped[str | None] = mapped_column(String(80), index=True, nullable=True)
    device_token: Mapped[str | None] = mapped_column(String(80), index=True, nullable=True)
    ip_token: Mapped[str | None] = mapped_column(String(80), index=True, nullable=True)
    beneficiary_age: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    transaction_status: Mapped[str] = mapped_column(String(32), default="COMPLETED", nullable=False)
    is_fraud_label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fraud_pattern: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source: Mapped[str] = mapped_column(String(32), default="api", nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class InsuranceClaimRecord(Base):
    __tablename__ = "insurance_claims"
    __table_args__ = (
        UniqueConstraint("tenant_id", "claim_id", name="uq_claim_tenant_claimid"),
        Index("ix_claim_tenant_sub", "tenant_id", "submission_date"),
        Index("ix_claim_provider", "tenant_id", "provider_token"),
        Index("ix_claim_payment", "tenant_id", "payment_account_token"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    claim_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    schema_version: Mapped[str] = mapped_column(String(16), default="1.0", nullable=False)
    policy_token: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    claimant_token: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    provider_token: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    agent_token: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    claim_type: Mapped[str] = mapped_column(String(48), nullable=False)
    claim_amount: Mapped[float] = mapped_column(Float, nullable=False)
    policy_start_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    incident_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    submission_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    payment_account_token: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    supporting_document_hashes: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    claim_status: Mapped[str] = mapped_column(String(32), default="SUBMITTED", nullable=False)
    is_fraud_label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_duplicate_label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fraud_pattern: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class LoanApplicationRecord(Base):
    __tablename__ = "loan_applications"
    __table_args__ = (
        UniqueConstraint("tenant_id", "application_id", name="uq_loan_tenant_appid"),
        Index("ix_loan_tenant_ts", "tenant_id", "application_timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    application_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    schema_version: Mapped[str] = mapped_column(String(16), default="1.0", nullable=False)
    applicant_token: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    loan_type: Mapped[str] = mapped_column(String(48), nullable=False)
    requested_amount: Mapped[float] = mapped_column(Float, nullable=False)
    income_band: Mapped[str] = mapped_column(String(32), nullable=False)
    application_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    device_token: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    bank_account_token: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    introducer_token: Mapped[str | None] = mapped_column(String(80), index=True, nullable=True)
    document_hashes: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    is_anomaly_label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    anomaly_pattern: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class RiskAssessmentRecord(Base):
    __tablename__ = "risk_assessments"
    __table_args__ = (
        Index("ix_risk_tenant_domain_ts", "tenant_id", "domain", "assessment_timestamp"),
    )

    assessment_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("asmt"))
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    domain: Mapped[str] = mapped_column(String(32), index=True, nullable=False)  # banking | insurance | lending
    entity_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    subject_token: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_band: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    model_probability: Mapped[float] = mapped_column(Float, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    graph_risk_indicators: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    matched_rules: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    explanation: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    assessment_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    recommended_next_step: Mapped[str] = mapped_column(String(160), nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)


class InvestigationCase(Base):
    __tablename__ = "investigation_cases"
    __table_args__ = (
        Index("ix_case_tenant_status_prio", "tenant_id", "status", "priority"),
    )

    case_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("case"))
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    domain: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    assessment_id: Mapped[str] = mapped_column(String(64), ForeignKey("risk_assessments.assessment_id"), index=True, nullable=False)
    primary_entity_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    subject_token: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="OPEN", index=True, nullable=False)
    priority: Mapped[str] = mapped_column(String(16), default="MEDIUM", index=True, nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    assigned_to_user_id: Mapped[str | None] = mapped_column(String(64), ForeignKey("users.user_id"), nullable=True)
    created_by: Mapped[str] = mapped_column(String(64), default="system", nullable=False)
    reviewer_user_id: Mapped[str | None] = mapped_column(String(64), ForeignKey("users.user_id"), nullable=True)
    disposition: Mapped[str | None] = mapped_column(String(64), nullable=True)
    review_rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class CaseNote(Base):
    __tablename__ = "case_notes"

    note_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("note"))
    case_id: Mapped[str] = mapped_column(String(64), ForeignKey("investigation_cases.case_id"), index=True, nullable=False)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    author_user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    author_email: Mapped[str] = mapped_column(String(200), nullable=False)
    note_type: Mapped[str] = mapped_column(String(32), default="NOTE", nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_refs: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    requires_approval: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    approved_by_user_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_tenant_ts", "tenant_id", "created_at"),
    )

    audit_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("aud"))
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    actor_user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    actor_email: Mapped[str] = mapped_column(String(200), nullable=False)
    actor_role: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str] = mapped_column(String(80), nullable=False)
    details: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class ModelRegistryRecord(Base):
    __tablename__ = "model_registry"

    model_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("mdl"))
    domain: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    stage: Mapped[str] = mapped_column(String(24), default="CANDIDATE", index=True, nullable=False)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(255), nullable=False)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    promotion_gate_passed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    approved_by: Mapped[str | None] = mapped_column(String(160), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    rollback_from_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class DeadLetterEvent(Base):
    __tablename__ = "dead_letter_events"

    dlq_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("dlq"))
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    domain: Mapped[str] = mapped_column(String(32), nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    raw_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    error_message: Mapped[str] = mapped_column(Text, nullable=False)
    retry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="FAILED", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class DataQualityReport(Base):
    __tablename__ = "data_quality_reports"

    report_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: new_id("dqr"))
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    domain: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    total_records: Mapped[int] = mapped_column(Integer, nullable=False)
    valid_records: Mapped[int] = mapped_column(Integer, nullable=False)
    duplicate_records: Mapped[int] = mapped_column(Integer, nullable=False)
    null_violations: Mapped[int] = mapped_column(Integer, nullable=False)
    schema_violations: Mapped[int] = mapped_column(Integer, nullable=False)
    quality_score: Mapped[float] = mapped_column(Float, nullable=False)
    details: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class IdempotencyRecord(Base):
    __tablename__ = "idempotency_records"
    __table_args__ = (
        UniqueConstraint("tenant_id", "idempotency_key", "endpoint", name="uq_idem_tenant_key_ep"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    endpoint: Mapped[str] = mapped_column(String(120), nullable=False)
    response_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
