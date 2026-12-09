"""Versioned REST API v1 routers for TRUSTGRAPH AI."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, Request, UploadFile, status
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from backend.agents.copilot import run_investigation_copilot
from backend.core.config import get_settings
from backend.core.database import get_db
from backend.domain.models import (
    BankTransactionRecord,
    CaseNote,
    DeadLetterEvent,
    InsuranceClaimRecord,
    InvestigationCase,
    LoanApplicationRecord,
    ModelRegistryRecord,
    RiskAssessmentRecord,
    Tenant,
    User,
)
from backend.repositories.platform import (
    check_idempotency,
    get_assessment_by_id,
    get_case_with_details,
    list_audit_logs,
    list_cases,
    list_data_quality_reports,
    list_models,
    list_recent_claims,
    list_recent_loans,
    list_recent_transactions,
    record_audit_log,
    save_idempotency,
)
from backend.schemas.api import (
    CaseAssignRequest,
    CaseNoteRequest,
    CaseReviewRequest,
    CopilotChatRequest,
    LoginRequest,
    ModelPromotionRequest,
    RiskAssessmentResponse,
    SettingsUpdateRequest,
    TokenResponse,
    UserCreateRequest,
    UserRoleUpdateRequest,
)
from backend.schemas.events import (
    BankTransactionEvent,
    InsuranceClaimEvent,
    LoanApplicationEvent,
)
from backend.security.auth import create_access_token, hash_password, verify_password
from backend.security.rbac import (
    AuthenticatedUser,
    get_current_user,
    require_permission,
)
from backend.services.data_quality import parse_csv_bytes, validate_and_normalize_batch
from backend.services.scoring_service import (
    score_banking_transaction,
    score_insurance_claim,
    score_loan_application,
)
from graph.store import get_graph_store
from ml.training.registry import promote_or_rollback_model
from monitoring.drift import run_drift_analysis
from rag.retrieval.vector_store import get_gnotheia_context_store, get_policy_vector_store
from streaming.pipeline import get_streaming_pipeline

router = APIRouter()


def _serialize_assessment(a: RiskAssessmentRecord, case_id: str | None = None) -> dict[str, Any]:
    return {
        "assessment_id": a.assessment_id,
        "tenant_id": a.tenant_id,
        "domain": a.domain,
        "entity_id": a.entity_id,
        "subject_token": a.subject_token,
        "risk_score": a.risk_score,
        "risk_band": a.risk_band,
        "model_probability": a.model_probability,
        "anomaly_score": a.anomaly_score,
        "graph_risk_indicators": a.graph_risk_indicators,
        "matched_rules": a.matched_rules,
        "explanation": a.explanation,
        "model_version": a.model_version,
        "assessment_timestamp": a.assessment_timestamp,
        "recommended_next_step": a.recommended_next_step,
        "case_id": case_id,
        "latency_ms": a.latency_ms,
    }


# ------------------------------------------------------------------------------
# Authentication & User Info
# ------------------------------------------------------------------------------
@router.post("/auth/login", response_model=TokenResponse, tags=["Authentication"])
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email.strip().lower()).first()
    if not user or not user.is_active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )
    settings = get_settings()
    token = create_access_token(
        {
            "sub": user.user_id,
            "tenant_id": user.tenant_id,
            "email": user.email,
            "role": user.role,
        }
    )
    record_audit_log(
        db,
        tenant_id=user.tenant_id,
        actor_user_id=user.user_id,
        actor_email=user.email,
        actor_role=user.role,
        action="USER_LOGIN",
        resource_type="auth",
        resource_id=user.user_id,
        ip_address=request.client.host if request.client else None,
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in_minutes": settings.access_token_expire_minutes,
        "user": {
            "user_id": user.user_id,
            "tenant_id": user.tenant_id,
            "email": user.email,
            "full_name": user.full_name,
            "role": user.role,
        },
    }


@router.get("/auth/me", tags=["Authentication"])
def me(user: AuthenticatedUser = Depends(get_current_user)):
    return {
        "user_id": user.user_id,
        "tenant_id": user.tenant_id,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
        "permissions": sorted(user.permissions),
    }


# ------------------------------------------------------------------------------
# Executive Overview (Live DB Aggregations)
# ------------------------------------------------------------------------------
@router.get("/overview", tags=["Overview"])
def executive_overview(
    user: AuthenticatedUser = Depends(require_permission("read:all")),
    db: Session = Depends(get_db),
):
    tid = user.tenant_id
    tx_count = db.query(func.count(BankTransactionRecord.id)).filter(BankTransactionRecord.tenant_id == tid).scalar() or 0
    claim_count = db.query(func.count(InsuranceClaimRecord.id)).filter(InsuranceClaimRecord.tenant_id == tid).scalar() or 0
    loan_count = db.query(func.count(LoanApplicationRecord.id)).filter(LoanApplicationRecord.tenant_id == tid).scalar() or 0

    total_assessments = (
        db.query(func.count(RiskAssessmentRecord.assessment_id))
        .filter(RiskAssessmentRecord.tenant_id == tid)
        .scalar()
        or 0
    )
    open_cases = (
        db.query(func.count(InvestigationCase.case_id))
        .filter(InvestigationCase.tenant_id == tid, InvestigationCase.status.in_(["OPEN", "IN_REVIEW", "ESCALATED"]))
        .scalar()
        or 0
    )
    critical_cases = (
        db.query(func.count(InvestigationCase.case_id))
        .filter(InvestigationCase.tenant_id == tid, InvestigationCase.priority == "CRITICAL")
        .scalar()
        or 0
    )

    band_rows = (
        db.query(RiskAssessmentRecord.risk_band, func.count(RiskAssessmentRecord.assessment_id))
        .filter(RiskAssessmentRecord.tenant_id == tid)
        .group_by(RiskAssessmentRecord.risk_band)
        .all()
    )
    risk_band_distribution = {band: int(cnt) for band, cnt in band_rows}

    domain_rows = (
        db.query(RiskAssessmentRecord.domain, func.count(RiskAssessmentRecord.assessment_id), func.avg(RiskAssessmentRecord.risk_score))
        .filter(RiskAssessmentRecord.tenant_id == tid)
        .group_by(RiskAssessmentRecord.domain)
        .all()
    )
    domain_breakdown = [
        {"domain": dom, "assessments": int(cnt), "avg_risk_score": round(float(avg_s or 0.0), 2)}
        for dom, cnt, avg_s in domain_rows
    ]

    approved_models = db.query(ModelRegistryRecord).filter(ModelRegistryRecord.stage == "APPROVED").all()
    recent_cases = list_cases(db, tenant_id=tid, limit=6)

    return {
        "tenant_id": tid,
        "totals": {
            "bank_transactions": int(tx_count),
            "insurance_claims": int(claim_count),
            "loan_applications": int(loan_count),
            "risk_assessments": int(total_assessments),
            "open_cases": int(open_cases),
            "critical_cases": int(critical_cases),
            "approved_models": len(approved_models),
        },
        "risk_band_distribution": risk_band_distribution,
        "domain_breakdown": domain_breakdown,
        "recent_high_priority_cases": [
            {
                "case_id": c.case_id,
                "domain": c.domain,
                "title": c.title,
                "status": c.status,
                "priority": c.priority,
                "risk_score": c.risk_score,
                "created_at": c.created_at,
            }
            for c in recent_cases
        ],
    }


# ------------------------------------------------------------------------------
# Real-Time Scoring & Streaming Ingestion
# ------------------------------------------------------------------------------
@router.post("/transactions/score", response_model=RiskAssessmentResponse, tags=["Banking"])
def score_transaction_endpoint(
    event: BankTransactionEvent,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: AuthenticatedUser = Depends(require_permission("score:events")),
    db: Session = Depends(get_db),
):
    endpoint = "POST:/api/v1/transactions/score"
    cached = check_idempotency(db, tenant_id=user.tenant_id, idempotency_key=idempotency_key, endpoint=endpoint)
    if cached is not None:
        return cached

    res = score_banking_transaction(db, tenant_id=user.tenant_id, event=event, actor_id=user.user_id)
    save_idempotency(
        db,
        tenant_id=user.tenant_id,
        idempotency_key=idempotency_key,
        endpoint=endpoint,
        response_json=json.loads(json.dumps(res, default=str)),
    )
    return res


@router.post("/transactions/events", tags=["Banking", "Streaming"])
async def ingest_transaction_stream_event(
    payload: dict[str, Any],
    user: AuthenticatedUser = Depends(require_permission("ingest:events")),
):
    pipeline = get_streaming_pipeline()
    return await pipeline.publish_transaction_event(user.tenant_id, payload)


@router.get("/streaming/stats", tags=["Streaming"])
def streaming_stats(user: AuthenticatedUser = Depends(require_permission("read:all"))):
    pipeline = get_streaming_pipeline()
    return {
        "published": pipeline.stats.published,
        "processed": pipeline.stats.processed,
        "duplicates_skipped": pipeline.stats.duplicates_skipped,
        "dlq_count": pipeline.stats.dlq_count,
        "retries": pipeline.stats.retries,
        "recent_assessments": pipeline.stats.recent_assessments,
    }


@router.get("/transactions", tags=["Banking"])
def get_transactions(
    account_token: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    user: AuthenticatedUser = Depends(require_permission("read:all")),
    db: Session = Depends(get_db),
):
    txs = list_recent_transactions(db, tenant_id=user.tenant_id, account_token=account_token, limit=limit)
    tx_ids = [t.transaction_id for t in txs]
    asmts = (
        db.query(RiskAssessmentRecord)
        .filter(
            RiskAssessmentRecord.tenant_id == user.tenant_id,
            RiskAssessmentRecord.domain == "banking",
            RiskAssessmentRecord.entity_id.in_(tx_ids),
        )
        .all()
        if tx_ids
        else []
    )
    asmt_map = {a.entity_id: a for a in asmts}
    return {
        "items": [
            {
                "transaction_id": t.transaction_id,
                "timestamp": t.timestamp,
                "sender_account_token": t.sender_account_token,
                "receiver_account_token": t.receiver_account_token,
                "amount": t.amount,
                "currency": t.currency,
                "transaction_type": t.transaction_type,
                "payment_channel": t.payment_channel,
                "device_token": t.device_token,
                "ip_token": t.ip_token,
                "beneficiary_age": t.beneficiary_age,
                "transaction_status": t.transaction_status,
                "fraud_pattern": t.fraud_pattern,
                "assessment": (
                    {
                        "assessment_id": asmt_map[t.transaction_id].assessment_id,
                        "risk_score": asmt_map[t.transaction_id].risk_score,
                        "risk_band": asmt_map[t.transaction_id].risk_band,
                    }
                    if t.transaction_id in asmt_map
                    else None
                ),
            }
            for t in txs
        ]
    }


@router.post("/claims/score", response_model=RiskAssessmentResponse, tags=["Insurance"])
def score_claim_endpoint(
    event: InsuranceClaimEvent,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: AuthenticatedUser = Depends(require_permission("score:events")),
    db: Session = Depends(get_db),
):
    endpoint = "POST:/api/v1/claims/score"
    cached = check_idempotency(db, tenant_id=user.tenant_id, idempotency_key=idempotency_key, endpoint=endpoint)
    if cached is not None:
        return cached
    res = score_insurance_claim(db, tenant_id=user.tenant_id, event=event, actor_id=user.user_id)
    save_idempotency(
        db,
        tenant_id=user.tenant_id,
        idempotency_key=idempotency_key,
        endpoint=endpoint,
        response_json=json.loads(json.dumps(res, default=str)),
    )
    return res


@router.get("/claims", tags=["Insurance"])
def get_claims(
    provider_token: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    user: AuthenticatedUser = Depends(require_permission("read:all")),
    db: Session = Depends(get_db),
):
    claims = list_recent_claims(db, tenant_id=user.tenant_id, provider_token=provider_token, limit=limit)
    cids = [c.claim_id for c in claims]
    asmts = (
        db.query(RiskAssessmentRecord)
        .filter(
            RiskAssessmentRecord.tenant_id == user.tenant_id,
            RiskAssessmentRecord.domain == "insurance",
            RiskAssessmentRecord.entity_id.in_(cids),
        )
        .all()
        if cids
        else []
    )
    asmt_map = {a.entity_id: a for a in asmts}
    return {
        "items": [
            {
                "claim_id": c.claim_id,
                "policy_token": c.policy_token,
                "claimant_token": c.claimant_token,
                "provider_token": c.provider_token,
                "agent_token": c.agent_token,
                "claim_type": c.claim_type,
                "claim_amount": c.claim_amount,
                "submission_date": c.submission_date,
                "payment_account_token": c.payment_account_token,
                "supporting_document_hashes": c.supporting_document_hashes,
                "claim_status": c.claim_status,
                "fraud_pattern": c.fraud_pattern,
                "assessment": (
                    {
                        "assessment_id": asmt_map[c.claim_id].assessment_id,
                        "risk_score": asmt_map[c.claim_id].risk_score,
                        "risk_band": asmt_map[c.claim_id].risk_band,
                    }
                    if c.claim_id in asmt_map
                    else None
                ),
            }
            for c in claims
        ]
    }


@router.post("/loan-applications/score", response_model=RiskAssessmentResponse, tags=["Lending"])
def score_loan_endpoint(
    event: LoanApplicationEvent,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: AuthenticatedUser = Depends(require_permission("score:events")),
    db: Session = Depends(get_db),
):
    endpoint = "POST:/api/v1/loan-applications/score"
    cached = check_idempotency(db, tenant_id=user.tenant_id, idempotency_key=idempotency_key, endpoint=endpoint)
    if cached is not None:
        return cached
    res = score_loan_application(db, tenant_id=user.tenant_id, event=event, actor_id=user.user_id)
    save_idempotency(
        db,
        tenant_id=user.tenant_id,
        idempotency_key=idempotency_key,
        endpoint=endpoint,
        response_json=json.loads(json.dumps(res, default=str)),
    )
    return res


@router.get("/loan-applications", tags=["Lending"])
def get_loan_applications(
    limit: int = Query(default=100, ge=1, le=500),
    user: AuthenticatedUser = Depends(require_permission("read:all")),
    db: Session = Depends(get_db),
):
    loans = list_recent_loans(db, tenant_id=user.tenant_id, limit=limit)
    lids = [ln.application_id for ln in loans]
    asmts = (
        db.query(RiskAssessmentRecord)
        .filter(
            RiskAssessmentRecord.tenant_id == user.tenant_id,
            RiskAssessmentRecord.domain == "lending",
            RiskAssessmentRecord.entity_id.in_(lids),
        )
        .all()
        if lids
        else []
    )
    asmt_map = {a.entity_id: a for a in asmts}
    return {
        "items": [
            {
                "application_id": ln.application_id,
                "applicant_token": ln.applicant_token,
                "loan_type": ln.loan_type,
                "requested_amount": ln.requested_amount,
                "income_band": ln.income_band,
                "application_timestamp": ln.application_timestamp,
                "device_token": ln.device_token,
                "bank_account_token": ln.bank_account_token,
                "introducer_token": ln.introducer_token,
                "anomaly_pattern": ln.anomaly_pattern,
                "assessment": (
                    {
                        "assessment_id": asmt_map[ln.application_id].assessment_id,
                        "risk_score": asmt_map[ln.application_id].risk_score,
                        "risk_band": asmt_map[ln.application_id].risk_band,
                    }
                    if ln.application_id in asmt_map
                    else None
                ),
            }
            for ln in loans
        ]
    }


@router.get("/risk-assessments/{assessment_id}", response_model=RiskAssessmentResponse, tags=["Risk Assessments"])
def get_risk_assessment(
    assessment_id: str,
    user: AuthenticatedUser = Depends(require_permission("read:all")),
    db: Session = Depends(get_db),
):
    asmt = get_assessment_by_id(db, tenant_id=user.tenant_id, assessment_id=assessment_id)
    if not asmt:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Risk assessment not found")
    case = (
        db.query(InvestigationCase)
        .filter(InvestigationCase.tenant_id == user.tenant_id, InvestigationCase.assessment_id == assessment_id)
        .first()
    )
    return _serialize_assessment(asmt, case.case_id if case else None)


# ------------------------------------------------------------------------------
# CSV Batch Ingestion & Data Quality
# ------------------------------------------------------------------------------
@router.post("/ingest/{domain}/csv", tags=["Data Ingestion"])
async def ingest_csv(
    domain: str,
    file: UploadFile = File(...),
    score_records: bool = Query(default=True),
    user: AuthenticatedUser = Depends(require_permission("ingest:events")),
    db: Session = Depends(get_db),
):
    if domain not in ("banking", "insurance", "lending"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported domain")
    settings = get_settings()
    raw_bytes = await file.read()
    if len(raw_bytes) > settings.max_csv_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"CSV upload exceeds maximum allowed size ({settings.max_csv_upload_bytes} bytes)",
        )
    try:
        rows = parse_csv_bytes(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid CSV encoding or format: {exc}")
    summary = validate_and_normalize_batch(db, tenant_id=user.tenant_id, domain=domain, raw_records=rows, source="csv")

    scored_count = 0
    if score_records:
        for evt in summary["valid_events"]:
            if domain == "banking":
                score_banking_transaction(db, tenant_id=user.tenant_id, event=evt, actor_id=user.user_id)
            elif domain == "insurance":
                score_insurance_claim(db, tenant_id=user.tenant_id, event=evt, actor_id=user.user_id)
            else:
                score_loan_application(db, tenant_id=user.tenant_id, event=evt, actor_id=user.user_id)
            scored_count += 1

    record_audit_log(
        db,
        tenant_id=user.tenant_id,
        actor_user_id=user.user_id,
        actor_email=user.email,
        actor_role=user.role,
        action="CSV_INGESTION",
        resource_type="data_quality_report",
        resource_id=summary["report_id"],
        details={"domain": domain, "valid_count": summary["valid_count"], "scored_count": scored_count},
    )
    return {
        "report_id": summary["report_id"],
        "total_records": summary["total_records"],
        "valid_count": summary["valid_count"],
        "scored_count": scored_count,
        "duplicate_count": summary["duplicate_count"],
        "schema_violations": summary["schema_violations"],
        "null_violations": summary["null_violations"],
        "quality_score": summary["quality_score"],
        "errors": summary["errors"],
    }


@router.get("/data-quality", tags=["Data Quality"])
def data_quality_overview(
    user: AuthenticatedUser = Depends(require_permission("dq:read")),
    db: Session = Depends(get_db),
):
    reports = list_data_quality_reports(db, tenant_id=user.tenant_id, limit=30)
    dlq = (
        db.query(DeadLetterEvent)
        .filter(DeadLetterEvent.tenant_id == user.tenant_id)
        .order_by(desc(DeadLetterEvent.created_at))
        .limit(30)
        .all()
    )
    drift_summary = None
    drift_file = Path("monitoring/reports/drift_summary.json")
    if drift_file.exists():
        drift_summary = json.loads(drift_file.read_text(encoding="utf-8"))

    return {
        "reports": [
            {
                "report_id": r.report_id,
                "domain": r.domain,
                "total_records": r.total_records,
                "valid_records": r.valid_records,
                "duplicate_records": r.duplicate_records,
                "null_violations": r.null_violations,
                "schema_violations": r.schema_violations,
                "quality_score": r.quality_score,
                "created_at": r.created_at,
            }
            for r in reports
        ],
        "dead_letter_events": [
            {
                "dlq_id": d.dlq_id,
                "domain": d.domain,
                "source": d.source,
                "error_message": d.error_message,
                "status": d.status,
                "created_at": d.created_at,
            }
            for d in dlq
        ],
        "drift_summary": drift_summary,
    }


@router.post("/data-quality/run-drift", tags=["Data Quality"])
def trigger_drift_check(
    user: AuthenticatedUser = Depends(require_permission("dq:read")),
    db: Session = Depends(get_db),
):
    import pandas as pd

    txs = (
        db.query(BankTransactionRecord)
        .filter(BankTransactionRecord.tenant_id == user.tenant_id)
        .order_by(BankTransactionRecord.timestamp.asc())
        .all()
    )
    if len(txs) < 40:
        raise HTTPException(status_code=400, detail="Insufficient transactions for drift calculation")
    df = pd.DataFrame(
        [
            {
                "transaction_id": t.transaction_id,
                "timestamp": t.timestamp,
                "sender_account_token": t.sender_account_token,
                "receiver_account_token": t.receiver_account_token,
                "amount": t.amount,
                "device_token": t.device_token,
                "ip_token": t.ip_token,
                "beneficiary_age": t.beneficiary_age,
                "transaction_type": t.transaction_type,
            }
            for t in txs
        ]
    )
    mid = len(df) // 2
    return run_drift_analysis(df.iloc[:mid], df.iloc[mid:])


# ------------------------------------------------------------------------------
# Graph Intelligence APIs
# ------------------------------------------------------------------------------
@router.get("/accounts/{account_id}/network", tags=["Graph Intelligence"])
def get_account_network(
    account_id: str,
    depth: int = Query(default=2, ge=1, le=3),
    limit: int = Query(default=80, ge=10, le=200),
    user: AuthenticatedUser = Depends(require_permission("read:all")),
):
    return get_graph_store().get_entity_network(
        tenant_id=user.tenant_id,
        entity_id=account_id,
        depth=depth,
        limit=limit,
    )


@router.get("/claims/{claim_id}/network", tags=["Graph Intelligence", "Insurance"])
def get_claim_network(
    claim_id: str,
    depth: int = Query(default=2, ge=1, le=3),
    limit: int = Query(default=80, ge=10, le=200),
    user: AuthenticatedUser = Depends(require_permission("read:all")),
):
    return get_graph_store().get_entity_network(
        tenant_id=user.tenant_id,
        entity_id=claim_id,
        depth=depth,
        limit=limit,
    )


@router.get("/graph/suspicious-networks", tags=["Graph Intelligence"])
def get_suspicious_networks(user: AuthenticatedUser = Depends(require_permission("read:all"))):
    return get_graph_store().detect_suspicious_networks(user.tenant_id)


@router.get("/graph/communities", tags=["Graph Intelligence"])
def get_graph_communities(
    top_k: int = Query(default=12, ge=3, le=30),
    user: AuthenticatedUser = Depends(require_permission("read:all")),
):
    return get_graph_store().get_communities_and_centrality(user.tenant_id, top_k=top_k)


@router.get("/accounts/{account_id}/intelligence", tags=["Banking", "Graph Intelligence"])
def get_account_intelligence(
    account_id: str,
    user: AuthenticatedUser = Depends(require_permission("read:all")),
    db: Session = Depends(get_db),
):
    txs = list_recent_transactions(db, tenant_id=user.tenant_id, account_token=account_id, limit=50)
    outbound = [t for t in txs if t.sender_account_token == account_id]
    inbound = [t for t in txs if t.receiver_account_token == account_id]
    cases = (
        db.query(InvestigationCase)
        .filter(
            InvestigationCase.tenant_id == user.tenant_id,
            InvestigationCase.subject_token == account_id,
        )
        .order_by(desc(InvestigationCase.created_at))
        .limit(20)
        .all()
    )
    graph = get_graph_store()
    network = graph.get_entity_network(tenant_id=user.tenant_id, entity_id=account_id, depth=2, limit=60)
    similar = graph.get_similar_accounts_node2vec(user.tenant_id, account_id, top_k=6)
    devices = sorted({t.device_token for t in outbound if t.device_token})
    ips = sorted({t.ip_token for t in outbound if t.ip_token})

    return {
        "account_token": account_id,
        "summary": {
            "total_transactions": len(txs),
            "outbound_count": len(outbound),
            "inbound_count": len(inbound),
            "outbound_volume": round(sum(t.amount for t in outbound), 2),
            "inbound_volume": round(sum(t.amount for t in inbound), 2),
            "unique_counterparties": len(
                {t.receiver_account_token for t in outbound} | {t.sender_account_token for t in inbound}
            ),
            "devices_observed": devices,
            "ips_observed": ips,
            "linked_cases_count": len(cases),
        },
        "graph_summary": network["summary"],
        "node2vec_similar_accounts": similar,
        "linked_cases": [
            {
                "case_id": c.case_id,
                "title": c.title,
                "priority": c.priority,
                "status": c.status,
                "risk_score": c.risk_score,
            }
            for c in cases
        ],
        "recent_transactions": [
            {
                "transaction_id": t.transaction_id,
                "timestamp": t.timestamp,
                "direction": "OUTBOUND" if t.sender_account_token == account_id else "INBOUND",
                "counterparty": (
                    t.receiver_account_token if t.sender_account_token == account_id else t.sender_account_token
                ),
                "amount": t.amount,
                "transaction_type": t.transaction_type,
                "beneficiary_age": t.beneficiary_age,
            }
            for t in txs[:20]
        ],
    }


# ------------------------------------------------------------------------------
# Investigation Case Management
# ------------------------------------------------------------------------------
@router.get("/cases", tags=["Case Management"])
def get_cases(
    domain: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    priority: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=300),
    user: AuthenticatedUser = Depends(require_permission("cases:read")),
    db: Session = Depends(get_db),
):
    cases = list_cases(db, tenant_id=user.tenant_id, domain=domain, status=status_filter, priority=priority, limit=limit)
    return {
        "items": [
            {
                "case_id": c.case_id,
                "domain": c.domain,
                "assessment_id": c.assessment_id,
                "primary_entity_id": c.primary_entity_id,
                "subject_token": c.subject_token,
                "title": c.title,
                "status": c.status,
                "priority": c.priority,
                "risk_score": c.risk_score,
                "assigned_to_user_id": c.assigned_to_user_id,
                "disposition": c.disposition,
                "reviewed_at": c.reviewed_at,
                "created_at": c.created_at,
                "updated_at": c.updated_at,
            }
            for c in cases
        ]
    }


@router.get("/cases/{case_id}", tags=["Case Management"])
def get_case_detail(
    case_id: str,
    user: AuthenticatedUser = Depends(require_permission("cases:read")),
    db: Session = Depends(get_db),
):
    case, assessment, notes = get_case_with_details(db, tenant_id=user.tenant_id, case_id=case_id)
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Investigation case not found")
    return {
        "case": {
            "case_id": case.case_id,
            "tenant_id": case.tenant_id,
            "domain": case.domain,
            "assessment_id": case.assessment_id,
            "primary_entity_id": case.primary_entity_id,
            "subject_token": case.subject_token,
            "title": case.title,
            "status": case.status,
            "priority": case.priority,
            "risk_score": case.risk_score,
            "assigned_to_user_id": case.assigned_to_user_id,
            "created_by": case.created_by,
            "reviewer_user_id": case.reviewer_user_id,
            "disposition": case.disposition,
            "review_rationale": case.review_rationale,
            "reviewed_at": case.reviewed_at,
            "created_at": case.created_at,
            "updated_at": case.updated_at,
        },
        "assessment": _serialize_assessment(assessment, case.case_id) if assessment else None,
        "notes": [
            {
                "note_id": n.note_id,
                "author_user_id": n.author_user_id,
                "author_email": n.author_email,
                "note_type": n.note_type,
                "content": n.content,
                "evidence_refs": n.evidence_refs,
                "requires_approval": n.requires_approval,
                "approved_by_user_id": n.approved_by_user_id,
                "approved_at": n.approved_at,
                "created_at": n.created_at,
            }
            for n in notes
        ],
    }


@router.post("/cases/{case_id}/notes", tags=["Case Management"])
def add_case_note(
    case_id: str,
    payload: CaseNoteRequest,
    user: AuthenticatedUser = Depends(require_permission("cases:write")),
    db: Session = Depends(get_db),
):
    case, _, _ = get_case_with_details(db, tenant_id=user.tenant_id, case_id=case_id)
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Investigation case not found")

    note = CaseNote(
        case_id=case.case_id,
        tenant_id=user.tenant_id,
        author_user_id=user.user_id,
        author_email=user.email,
        note_type=payload.note_type,
        content=payload.content,
        evidence_refs=payload.evidence_refs,
        requires_approval=payload.requires_approval,
    )
    db.add(note)
    if case.status == "OPEN":
        case.status = "IN_REVIEW"
    db.commit()
    db.refresh(note)

    record_audit_log(
        db,
        tenant_id=user.tenant_id,
        actor_user_id=user.user_id,
        actor_email=user.email,
        actor_role=user.role,
        action="CASE_NOTE_ADDED",
        resource_type="investigation_case",
        resource_id=case.case_id,
        details={"note_id": note.note_id, "note_type": payload.note_type},
    )
    return {
        "note_id": note.note_id,
        "case_id": case.case_id,
        "note_type": note.note_type,
        "created_at": note.created_at,
    }


@router.post("/cases/{case_id}/assign", tags=["Case Management"])
def assign_case(
    case_id: str,
    payload: CaseAssignRequest,
    user: AuthenticatedUser = Depends(require_permission("cases:assign")),
    db: Session = Depends(get_db),
):
    case, _, _ = get_case_with_details(db, tenant_id=user.tenant_id, case_id=case_id)
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Investigation case not found")
    assignee = (
        db.query(User)
        .filter(User.tenant_id == user.tenant_id, User.user_id == payload.assigned_to_user_id)
        .first()
    )
    if not assignee:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Assignee user not found in tenant")
    case.assigned_to_user_id = assignee.user_id
    if case.status == "OPEN":
        case.status = "IN_REVIEW"
    db.commit()

    record_audit_log(
        db,
        tenant_id=user.tenant_id,
        actor_user_id=user.user_id,
        actor_email=user.email,
        actor_role=user.role,
        action="CASE_ASSIGNED",
        resource_type="investigation_case",
        resource_id=case.case_id,
        details={"assigned_to": assignee.email},
    )
    return {"case_id": case.case_id, "assigned_to_user_id": assignee.user_id, "status": case.status}


@router.post("/cases/{case_id}/review", tags=["Case Management"])
def review_case(
    case_id: str,
    payload: CaseReviewRequest,
    user: AuthenticatedUser = Depends(require_permission("cases:review")),
    db: Session = Depends(get_db),
):
    case, _, notes = get_case_with_details(db, tenant_id=user.tenant_id, case_id=case_id)
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Investigation case not found")

    now = datetime.now(timezone.utc)
    case.disposition = payload.disposition
    case.review_rationale = payload.rationale
    case.status = payload.case_status
    case.reviewer_user_id = user.user_id
    case.reviewed_at = now

    # Approve any pending copilot notes on review sign-off
    for n in notes:
        if n.requires_approval and not n.approved_by_user_id:
            n.approved_by_user_id = user.user_id
            n.approved_at = now

    db.add(
        CaseNote(
            case_id=case.case_id,
            tenant_id=user.tenant_id,
            author_user_id=user.user_id,
            author_email=user.email,
            note_type="REVIEW_DECISION",
            content=f"Disposition: {payload.disposition} | Status: {payload.case_status} | Rationale: {payload.rationale}",
            evidence_refs=[case.assessment_id],
        )
    )
    db.commit()
    db.refresh(case)

    record_audit_log(
        db,
        tenant_id=user.tenant_id,
        actor_user_id=user.user_id,
        actor_email=user.email,
        actor_role=user.role,
        action="CASE_REVIEW_RECORDED",
        resource_type="investigation_case",
        resource_id=case.case_id,
        details={"disposition": payload.disposition, "case_status": payload.case_status},
    )
    return {
        "case_id": case.case_id,
        "status": case.status,
        "disposition": case.disposition,
        "reviewed_at": case.reviewed_at,
        "reviewer_user_id": case.reviewer_user_id,
    }


# ------------------------------------------------------------------------------
# Model Registry & Performance Reports
# ------------------------------------------------------------------------------
@router.get("/models", tags=["MLOps"])
def get_models(
    domain: str | None = Query(default=None),
    user: AuthenticatedUser = Depends(require_permission("models:read")),
    db: Session = Depends(get_db),
):
    models = list_models(db, domain=domain)
    return {
        "items": [
            {
                "model_id": m.model_id,
                "domain": m.domain,
                "model_name": m.model_name,
                "algorithm": m.algorithm,
                "version": m.version,
                "stage": m.stage,
                "promotion_gate_passed": m.promotion_gate_passed,
                "approved_by": m.approved_by,
                "approved_at": m.approved_at,
                "rollback_from_version": m.rollback_from_version,
                "created_at": m.created_at,
                "headline_metrics": m.metrics.get("comparisons", {}).get("hybrid_graph_ml", {}),
            }
            for m in models
        ]
    }


@router.get("/models/{model_id}/performance", tags=["MLOps"])
def get_model_performance(
    model_id: str,
    user: AuthenticatedUser = Depends(require_permission("models:read")),
    db: Session = Depends(get_db),
):
    model = db.query(ModelRegistryRecord).filter(ModelRegistryRecord.model_id == model_id).first()
    if not model:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found")
    return {
        "model_id": model.model_id,
        "domain": model.domain,
        "model_name": model.model_name,
        "version": model.version,
        "stage": model.stage,
        "promotion_gate_passed": model.promotion_gate_passed,
        "evaluation": model.metrics,
    }


@router.post("/models/{model_id}/promote", tags=["MLOps"])
def promote_model(
    model_id: str,
    payload: ModelPromotionRequest,
    user: AuthenticatedUser = Depends(require_permission("models:manage")),
    db: Session = Depends(get_db),
):
    updated = promote_or_rollback_model(
        db,
        model_id=model_id,
        target_stage=payload.stage,
        reason=payload.reason,
        actor_user_id=user.user_id,
        actor_email=user.email,
        actor_role=user.role,
        tenant_id=user.tenant_id,
    )
    return {
        "model_id": updated.model_id,
        "model_name": updated.model_name,
        "version": updated.version,
        "stage": updated.stage,
        "rollback_from_version": updated.rollback_from_version,
    }


# ------------------------------------------------------------------------------
# Agentic Investigation Copilot & Knowledge Base
# ------------------------------------------------------------------------------
@router.post("/copilot/chat", tags=["AI Copilot"])
def copilot_chat(
    payload: CopilotChatRequest,
    user: AuthenticatedUser = Depends(require_permission("copilot:use")),
    db: Session = Depends(get_db),
):
    result = run_investigation_copilot(
        db,
        tenant_id=user.tenant_id,
        question=payload.question,
        case_id=payload.case_id,
        domain=payload.domain,
        entity_id=payload.entity_id,
    )
    saved_note_id = None
    if payload.save_to_case and payload.case_id:
        case = (
            db.query(InvestigationCase)
            .filter(InvestigationCase.tenant_id == user.tenant_id, InvestigationCase.case_id == payload.case_id)
            .first()
        )
        if case:
            note = CaseNote(
                case_id=case.case_id,
                tenant_id=user.tenant_id,
                author_user_id=user.user_id,
                author_email=user.email,
                note_type="COPILOT_SUMMARY",
                content=result["answer"],
                evidence_refs=[c["doc_id"] for c in result["policy_citations"]],
                requires_approval=True,
            )
            db.add(note)
            db.commit()
            db.refresh(note)
            saved_note_id = note.note_id

    record_audit_log(
        db,
        tenant_id=user.tenant_id,
        actor_user_id=user.user_id,
        actor_email=user.email,
        actor_role=user.role,
        action="COPILOT_QUERY",
        resource_type="copilot",
        resource_id=payload.case_id or payload.entity_id or "general",
        details={"intent": result["intent"], "tools": result["tools_invoked"], "saved_note_id": saved_note_id},
    )
    return {**result, "saved_note_id": saved_note_id}


@router.get("/knowledge-base", tags=["Knowledge Base"])
def knowledge_base(
    q: str | None = Query(default=None),
    domain: str | None = Query(default=None),
    include_gnotheia: bool = Query(default=False),
    user: AuthenticatedUser = Depends(require_permission("read:all")),
):
    store = get_policy_vector_store()
    if q:
        response: dict[str, Any] = {"query": q, "results": store.search(q, domain=domain, top_k=5)}
        if include_gnotheia:
            g_store = get_gnotheia_context_store()
            response["insurance_contexts"] = g_store.search(q, top_k=5)
        return response
    docs = store.list_documents()
    if domain:
        docs = [d for d in docs if d["domain"] in (domain, "all")]
    payload: dict[str, Any] = {"documents": docs}
    if include_gnotheia:
        payload["gnotheia_stats"] = get_gnotheia_context_store().stats()
    return payload


@router.get("/knowledge-base/insurance-contexts", tags=["Knowledge Base"])
def search_insurance_contexts(
    q: str = Query(default="household snow ice property damage policy mismatch"),
    top_k: int = Query(default=5, ge=1, le=20),
    user: AuthenticatedUser = Depends(require_permission("read:all")),
):
    g_store = get_gnotheia_context_store()
    return {
        "query": q,
        "stats": g_store.stats(),
        "results": g_store.search(q, top_k=top_k),
    }


# ------------------------------------------------------------------------------
# Administration, Audit Logs & System Settings
# ------------------------------------------------------------------------------
@router.get("/users", tags=["Administration"])
def list_users(
    user: AuthenticatedUser = Depends(require_permission("users:manage")),
    db: Session = Depends(get_db),
):
    users = db.query(User).filter(User.tenant_id == user.tenant_id).all()
    return {
        "items": [
            {
                "user_id": u.user_id,
                "email": u.email,
                "full_name": u.full_name,
                "role": u.role,
                "is_active": u.is_active,
                "created_at": u.created_at,
            }
            for u in users
        ]
    }


@router.post("/users", status_code=status.HTTP_201_CREATED, tags=["Administration"])
def create_user(
    payload: UserCreateRequest,
    user: AuthenticatedUser = Depends(require_permission("users:manage")),
    db: Session = Depends(get_db),
):
    email = payload.email.strip().lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")
    new_u = User(
        tenant_id=user.tenant_id,
        email=email,
        full_name=payload.full_name,
        role=payload.role,
        password_hash=hash_password(payload.password),
    )
    db.add(new_u)
    db.commit()
    db.refresh(new_u)

    record_audit_log(
        db,
        tenant_id=user.tenant_id,
        actor_user_id=user.user_id,
        actor_email=user.email,
        actor_role=user.role,
        action="USER_CREATED",
        resource_type="user",
        resource_id=new_u.user_id,
        details={"email": new_u.email, "role": new_u.role},
    )
    return {"user_id": new_u.user_id, "email": new_u.email, "role": new_u.role}


@router.patch("/users/{target_user_id}", tags=["Administration"])
def update_user_role(
    target_user_id: str,
    payload: UserRoleUpdateRequest,
    user: AuthenticatedUser = Depends(require_permission("users:manage")),
    db: Session = Depends(get_db),
):
    target = db.query(User).filter(User.tenant_id == user.tenant_id, User.user_id == target_user_id).first()
    if not target:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    target.role = payload.role
    target.is_active = payload.is_active
    db.commit()
    record_audit_log(
        db,
        tenant_id=user.tenant_id,
        actor_user_id=user.user_id,
        actor_email=user.email,
        actor_role=user.role,
        action="USER_UPDATED",
        resource_type="user",
        resource_id=target.user_id,
        details={"role": target.role, "is_active": target.is_active},
    )
    return {"user_id": target.user_id, "role": target.role, "is_active": target.is_active}


@router.get("/audit-logs", tags=["Audit"])
def get_audit_logs(
    limit: int = Query(default=150, ge=1, le=500),
    user: AuthenticatedUser = Depends(require_permission("audit:read")),
    db: Session = Depends(get_db),
):
    logs = list_audit_logs(db, tenant_id=user.tenant_id, limit=limit)
    return {
        "items": [
            {
                "audit_id": a.audit_id,
                "actor_email": a.actor_email,
                "actor_role": a.actor_role,
                "action": a.action,
                "resource_type": a.resource_type,
                "resource_id": a.resource_id,
                "details": a.details,
                "request_id": a.request_id,
                "created_at": a.created_at,
            }
            for a in logs
        ]
    }


@router.get("/settings", tags=["Settings"])
def get_system_settings(
    user: AuthenticatedUser = Depends(require_permission("read:all")),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    tenant = db.query(Tenant).filter(Tenant.tenant_id == user.tenant_id).first()
    return {
        "app_name": settings.app_name,
        "app_env": settings.app_env,
        "llm_provider": settings.llm_provider,
        "neo4j_enabled": settings.neo4j_enabled,
        "kafka_enabled": settings.kafka_enabled,
        "redis_enabled": settings.redis_enabled,
        "risk_bands": {
            "low_max": settings.risk_band_low_max,
            "medium_max": settings.risk_band_medium_max,
            "high_max": settings.risk_band_high_max,
        },
        "tenant": {
            "tenant_id": tenant.tenant_id if tenant else user.tenant_id,
            "name": tenant.name if tenant else "Tenant",
            "config_json": tenant.config_json if tenant else {},
        },
    }


@router.patch("/settings", tags=["Settings"])
def update_system_settings(
    payload: SettingsUpdateRequest,
    user: AuthenticatedUser = Depends(require_permission("settings:manage")),
    db: Session = Depends(get_db),
):
    if not (payload.risk_band_low_max < payload.risk_band_medium_max < payload.risk_band_high_max):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Risk band thresholds must satisfy low_max < medium_max < high_max",
        )
    settings = get_settings()
    settings.risk_band_low_max = payload.risk_band_low_max
    settings.risk_band_medium_max = payload.risk_band_medium_max
    settings.risk_band_high_max = payload.risk_band_high_max

    record_audit_log(
        db,
        tenant_id=user.tenant_id,
        actor_user_id=user.user_id,
        actor_email=user.email,
        actor_role=user.role,
        action="SETTINGS_UPDATED",
        resource_type="settings",
        resource_id=user.tenant_id,
        details=payload.model_dump(),
    )
    return {
        "risk_bands": {
            "low_max": settings.risk_band_low_max,
            "medium_max": settings.risk_band_medium_max,
            "high_max": settings.risk_band_high_max,
        }
    }
