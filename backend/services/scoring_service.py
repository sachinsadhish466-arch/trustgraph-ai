"""Domain-isolated risk scoring, graph enrichment, and automated case generation services."""

from datetime import timedelta
import time
from typing import Any

from sqlalchemy.orm import Session

from backend.core.metrics import CASES_CREATED_TOTAL, RISK_SCORING_COUNT, RISK_SCORING_LATENCY
from backend.domain.models import (
    BankTransactionRecord,
    CaseNote,
    InsuranceClaimRecord,
    InvestigationCase,
    LoanApplicationRecord,
    RiskAssessmentRecord,
)
from backend.schemas.events import (
    BankTransactionEvent,
    InsuranceClaimEvent,
    LoanApplicationEvent,
)
from graph.store import get_graph_store
from ml.features.banking import compute_single_banking_features
from ml.features.insurance import compute_single_insurance_features
from ml.features.lending import compute_single_lending_features
from ml.inference.predictor import score_with_fusion
from ml.training.registry import get_approved_model_artifact


def _maybe_create_case(
    db: Session,
    *,
    tenant_id: str,
    domain: str,
    assessment: RiskAssessmentRecord,
    title: str,
    created_by: str,
) -> InvestigationCase | None:
    """Auto-create an investigation case for HIGH/CRITICAL risk assessments."""
    if assessment.risk_band not in ("HIGH", "CRITICAL"):
        return None
    priority = "CRITICAL" if assessment.risk_band == "CRITICAL" else "HIGH"
    case = InvestigationCase(
        tenant_id=tenant_id,
        domain=domain,
        assessment_id=assessment.assessment_id,
        primary_entity_id=assessment.entity_id,
        subject_token=assessment.subject_token,
        title=title[:240],
        status="OPEN",
        priority=priority,
        risk_score=assessment.risk_score,
        created_by=created_by,
    )
    db.add(case)
    db.flush()
    note = CaseNote(
        case_id=case.case_id,
        tenant_id=tenant_id,
        author_user_id="system",
        author_email="engine@trustgraph.ai",
        note_type="NOTE",
        content=(
            f"Automated alert generated ({assessment.risk_band}, score {assessment.risk_score}/100). "
            f"Summary: {assessment.explanation.get('summary', 'See risk assessment details.')}"
        ),
        evidence_refs=[assessment.assessment_id, assessment.entity_id],
    )
    db.add(note)
    CASES_CREATED_TOTAL.labels(domain=domain, priority=priority).inc()
    return case


def score_banking_transaction(
    db: Session,
    *,
    tenant_id: str,
    event: BankTransactionEvent,
    actor_id: str = "system",
    persist_event: bool = True,
) -> dict[str, Any]:
    """End-to-end banking transaction validation, feature enrichment, ML+Graph scoring, and case creation."""
    start = time.perf_counter()
    graph = get_graph_store()

    if persist_event:
        existing = (
            db.query(BankTransactionRecord)
            .filter(
                BankTransactionRecord.tenant_id == tenant_id,
                BankTransactionRecord.transaction_id == event.transaction_id,
            )
            .first()
        )
        if existing is None:
            db.add(
                BankTransactionRecord(
                    tenant_id=tenant_id,
                    transaction_id=event.transaction_id,
                    schema_version=event.schema_version,
                    timestamp=event.timestamp,
                    sender_account_token=event.sender_account_token,
                    receiver_account_token=event.receiver_account_token,
                    amount=event.amount,
                    currency=event.currency,
                    transaction_type=event.transaction_type,
                    payment_channel=event.payment_channel,
                    merchant_token=event.merchant_token,
                    device_token=event.device_token,
                    ip_token=event.ip_token,
                    beneficiary_age=event.beneficiary_age,
                    transaction_status=event.transaction_status,
                    source="api",
                )
            )
            db.flush()

    # Fetch causal sender history strictly before event.timestamp
    sender_rows = (
        db.query(BankTransactionRecord)
        .filter(
            BankTransactionRecord.tenant_id == tenant_id,
            BankTransactionRecord.sender_account_token == event.sender_account_token,
            BankTransactionRecord.timestamp < event.timestamp,
        )
        .order_by(BankTransactionRecord.timestamp.desc())
        .limit(100)
        .all()
    )
    sender_history = [{"timestamp": r.timestamp, "amount": r.amount} for r in sender_rows]
    is_first_pair = (
        db.query(BankTransactionRecord)
        .filter(
            BankTransactionRecord.tenant_id == tenant_id,
            BankTransactionRecord.sender_account_token == event.sender_account_token,
            BankTransactionRecord.receiver_account_token == event.receiver_account_token,
            BankTransactionRecord.timestamp < event.timestamp,
        )
        .first()
        is None
    )

    lookback_24h = event.timestamp - timedelta(hours=24)
    lookback_1h = event.timestamp - timedelta(hours=1)
    receiver_in_24h = (
        db.query(BankTransactionRecord)
        .filter(
            BankTransactionRecord.tenant_id == tenant_id,
            BankTransactionRecord.receiver_account_token == event.receiver_account_token,
            BankTransactionRecord.timestamp >= lookback_24h,
            BankTransactionRecord.timestamp < event.timestamp,
        )
        .count()
    )
    inbound_rows = (
        db.query(BankTransactionRecord)
        .filter(
            BankTransactionRecord.tenant_id == tenant_id,
            BankTransactionRecord.receiver_account_token == event.sender_account_token,
            BankTransactionRecord.timestamp >= lookback_1h,
            BankTransactionRecord.timestamp < event.timestamp,
        )
        .all()
    )
    recent_inbound_sum_1h = sum(r.amount for r in inbound_rows)

    graph_signals = graph.get_banking_signals(
        tenant_id=tenant_id,
        sender=event.sender_account_token,
        receiver=event.receiver_account_token,
        device_token=event.device_token,
        ip_token=event.ip_token,
        cutoff_ts=event.timestamp,
    )

    features = compute_single_banking_features(
        amount=event.amount,
        timestamp=event.timestamp,
        beneficiary_age=event.beneficiary_age,
        transaction_type=event.transaction_type,
        sender_history=sender_history,
        receiver_recent_in_24h=receiver_in_24h,
        recent_inbound_sum_1h=recent_inbound_sum_1h,
        is_first_time_pair=is_first_pair,
        graph_signals=graph_signals,
    )

    artifact_path = get_approved_model_artifact(db, "banking_fraud")
    result = score_with_fusion(
        task_name="banking_fraud",
        domain="banking",
        features=features,
        graph_indicators=graph_signals["indicators"],
        artifact_path=artifact_path,
    )

    # Enrich graph after computing causal signals
    graph.ingest_transaction(
        tenant_id=tenant_id,
        transaction_id=event.transaction_id,
        sender=event.sender_account_token,
        receiver=event.receiver_account_token,
        amount=event.amount,
        timestamp=event.timestamp,
        transaction_type=event.transaction_type,
        payment_channel=event.payment_channel,
        device_token=event.device_token,
        ip_token=event.ip_token,
        merchant_token=event.merchant_token,
    )

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    assessment = RiskAssessmentRecord(
        tenant_id=tenant_id,
        domain="banking",
        entity_id=event.transaction_id,
        subject_token=event.sender_account_token,
        risk_score=result["risk_score"],
        risk_band=result["risk_band"],
        model_probability=result["model_probability"],
        anomaly_score=result["anomaly_score"],
        graph_risk_indicators=result["graph_risk_indicators"],
        matched_rules=result["matched_rules"],
        explanation=result["explanation"],
        model_version=result["model_version"],
        recommended_next_step=result["recommended_next_step"],
        latency_ms=latency_ms,
    )
    db.add(assessment)
    db.flush()

    case = _maybe_create_case(
        db,
        tenant_id=tenant_id,
        domain="banking",
        assessment=assessment,
        title=f"Banking Alert: {event.transaction_id} ({event.sender_account_token} -> {event.receiver_account_token})",
        created_by=actor_id,
    )
    db.commit()
    db.refresh(assessment)

    RISK_SCORING_COUNT.labels(domain="banking", risk_band=assessment.risk_band).inc()
    RISK_SCORING_LATENCY.labels(domain="banking").observe(latency_ms / 1000.0)

    return {
        "assessment_id": assessment.assessment_id,
        "tenant_id": tenant_id,
        "domain": "banking",
        "entity_id": assessment.entity_id,
        "subject_token": assessment.subject_token,
        "risk_score": assessment.risk_score,
        "risk_band": assessment.risk_band,
        "model_probability": assessment.model_probability,
        "anomaly_score": assessment.anomaly_score,
        "graph_risk_indicators": assessment.graph_risk_indicators,
        "matched_rules": assessment.matched_rules,
        "explanation": assessment.explanation,
        "model_version": assessment.model_version,
        "assessment_timestamp": assessment.assessment_timestamp,
        "recommended_next_step": assessment.recommended_next_step,
        "case_id": case.case_id if case else None,
        "latency_ms": latency_ms,
    }


def score_insurance_claim(
    db: Session,
    *,
    tenant_id: str,
    event: InsuranceClaimEvent,
    actor_id: str = "system",
    persist_event: bool = True,
) -> dict[str, Any]:
    """End-to-end insurance claim validation, duplicate doc check, graph cluster scoring, and case creation."""
    start = time.perf_counter()
    graph = get_graph_store()

    if persist_event:
        existing = (
            db.query(InsuranceClaimRecord)
            .filter(
                InsuranceClaimRecord.tenant_id == tenant_id,
                InsuranceClaimRecord.claim_id == event.claim_id,
            )
            .first()
        )
        if existing is None:
            db.add(
                InsuranceClaimRecord(
                    tenant_id=tenant_id,
                    claim_id=event.claim_id,
                    schema_version=event.schema_version,
                    policy_token=event.policy_token,
                    claimant_token=event.claimant_token,
                    provider_token=event.provider_token,
                    agent_token=event.agent_token,
                    claim_type=event.claim_type,
                    claim_amount=event.claim_amount,
                    policy_start_date=event.policy_start_date,
                    incident_date=event.incident_date,
                    submission_date=event.submission_date,
                    payment_account_token=event.payment_account_token,
                    supporting_document_hashes=event.supporting_document_hashes,
                    claim_status=event.claim_status,
                )
            )
            db.flush()

    prior_claims = (
        db.query(InsuranceClaimRecord)
        .filter(
            InsuranceClaimRecord.tenant_id == tenant_id,
            InsuranceClaimRecord.claim_id != event.claim_id,
            InsuranceClaimRecord.submission_date <= event.submission_date,
        )
        .all()
    )
    doc_reuse = 0
    claimant_prior = 0
    policy_prior = 0
    agent_vol = 0
    doc_set = set(event.supporting_document_hashes)
    for pc in prior_claims:
        if pc.claimant_token == event.claimant_token:
            claimant_prior += 1
        if pc.policy_token == event.policy_token:
            policy_prior += 1
        if pc.agent_token == event.agent_token:
            agent_vol += 1
        if doc_set and doc_set.intersection(set(pc.supporting_document_hashes or [])):
            doc_reuse += 1

    graph_signals = graph.get_insurance_signals(
        tenant_id=tenant_id,
        provider_token=event.provider_token,
        agent_token=event.agent_token,
        payment_account_token=event.payment_account_token,
        cutoff_ts=event.submission_date,
    )
    if doc_reuse > 0:
        graph_signals["indicators"].append({
            "indicator": "DUPLICATE_DOCUMENT_HASH",
            "severity": "HIGH",
            "evidence": f"Supporting document hash matches {doc_reuse} prior claim(s)",
        })

    features = compute_single_insurance_features(
        claim_amount=event.claim_amount,
        claim_type=event.claim_type,
        policy_start_date=event.policy_start_date,
        incident_date=event.incident_date,
        submission_date=event.submission_date,
        doc_hashes=event.supporting_document_hashes,
        doc_hash_reuse_count=doc_reuse,
        claimant_prior_claims=claimant_prior,
        policy_prior_claims=policy_prior,
        agent_claim_volume=agent_vol,
        graph_signals=graph_signals,
    )

    artifact_path = get_approved_model_artifact(db, "insurance_fraud")
    result = score_with_fusion(
        task_name="insurance_fraud",
        domain="insurance",
        features=features,
        graph_indicators=graph_signals["indicators"],
        artifact_path=artifact_path,
    )

    graph.ingest_claim(
        tenant_id=tenant_id,
        claim_id=event.claim_id,
        policy_token=event.policy_token,
        claimant_token=event.claimant_token,
        provider_token=event.provider_token,
        agent_token=event.agent_token,
        payment_account_token=event.payment_account_token,
        claim_amount=event.claim_amount,
        claim_type=event.claim_type,
        timestamp=event.submission_date,
    )

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    assessment = RiskAssessmentRecord(
        tenant_id=tenant_id,
        domain="insurance",
        entity_id=event.claim_id,
        subject_token=event.claimant_token,
        risk_score=result["risk_score"],
        risk_band=result["risk_band"],
        model_probability=result["model_probability"],
        anomaly_score=result["anomaly_score"],
        graph_risk_indicators=result["graph_risk_indicators"],
        matched_rules=result["matched_rules"],
        explanation=result["explanation"],
        model_version=result["model_version"],
        recommended_next_step=result["recommended_next_step"],
        latency_ms=latency_ms,
    )
    db.add(assessment)
    db.flush()

    case = _maybe_create_case(
        db,
        tenant_id=tenant_id,
        domain="insurance",
        assessment=assessment,
        title=f"Insurance Claim Alert: {event.claim_id} (Provider {event.provider_token})",
        created_by=actor_id,
    )
    db.commit()
    db.refresh(assessment)

    RISK_SCORING_COUNT.labels(domain="insurance", risk_band=assessment.risk_band).inc()
    RISK_SCORING_LATENCY.labels(domain="insurance").observe(latency_ms / 1000.0)

    return {
        "assessment_id": assessment.assessment_id,
        "tenant_id": tenant_id,
        "domain": "insurance",
        "entity_id": assessment.entity_id,
        "subject_token": assessment.subject_token,
        "risk_score": assessment.risk_score,
        "risk_band": assessment.risk_band,
        "model_probability": assessment.model_probability,
        "anomaly_score": assessment.anomaly_score,
        "graph_risk_indicators": assessment.graph_risk_indicators,
        "matched_rules": assessment.matched_rules,
        "explanation": assessment.explanation,
        "model_version": assessment.model_version,
        "assessment_timestamp": assessment.assessment_timestamp,
        "recommended_next_step": assessment.recommended_next_step,
        "case_id": case.case_id if case else None,
        "latency_ms": latency_ms,
    }


def score_loan_application(
    db: Session,
    *,
    tenant_id: str,
    event: LoanApplicationEvent,
    actor_id: str = "system",
    persist_event: bool = True,
) -> dict[str, Any]:
    """End-to-end NBFC/Lending application anomaly scoring and case generation."""
    start = time.perf_counter()
    graph = get_graph_store()

    if persist_event:
        existing = (
            db.query(LoanApplicationRecord)
            .filter(
                LoanApplicationRecord.tenant_id == tenant_id,
                LoanApplicationRecord.application_id == event.application_id,
            )
            .first()
        )
        if existing is None:
            db.add(
                LoanApplicationRecord(
                    tenant_id=tenant_id,
                    application_id=event.application_id,
                    schema_version=event.schema_version,
                    applicant_token=event.applicant_token,
                    loan_type=event.loan_type,
                    requested_amount=event.requested_amount,
                    income_band=event.income_band,
                    application_timestamp=event.application_timestamp,
                    device_token=event.device_token,
                    bank_account_token=event.bank_account_token,
                    introducer_token=event.introducer_token,
                    document_hashes=event.document_hashes,
                )
            )
            db.flush()

    prior_apps = (
        db.query(LoanApplicationRecord)
        .filter(
            LoanApplicationRecord.tenant_id == tenant_id,
            LoanApplicationRecord.application_id != event.application_id,
            LoanApplicationRecord.application_timestamp <= event.application_timestamp,
        )
        .all()
    )
    apps_48h = 0
    apps_total = 0
    doc_reuse = 0
    doc_set = set(event.document_hashes)
    cutoff_48h = event.application_timestamp - timedelta(hours=48)
    for app_rec in prior_apps:
        if app_rec.applicant_token == event.applicant_token:
            apps_total += 1
            ts = app_rec.application_timestamp
            if ts.tzinfo is None and cutoff_48h.tzinfo is not None:
                ts = ts.replace(tzinfo=cutoff_48h.tzinfo)
            if ts >= cutoff_48h:
                apps_48h += 1
        if doc_set and doc_set.intersection(set(app_rec.document_hashes or [])):
            doc_reuse += 1

    graph_signals = graph.get_lending_signals(
        tenant_id=tenant_id,
        device_token=event.device_token,
        bank_account_token=event.bank_account_token,
        introducer_token=event.introducer_token,
        cutoff_ts=event.application_timestamp,
    )
    if doc_reuse > 0:
        graph_signals["indicators"].append({
            "indicator": "KYC_DOCUMENT_HASH_REUSE",
            "severity": "HIGH",
            "evidence": f"Document hash observed in {doc_reuse} prior loan application(s)",
        })

    features = compute_single_lending_features(
        requested_amount=event.requested_amount,
        income_band=event.income_band,
        doc_hashes=event.document_hashes,
        has_introducer=bool(event.introducer_token),
        applicant_prior_apps_48h=apps_48h,
        applicant_total_prior_apps=apps_total,
        doc_hash_reuse_count=doc_reuse,
        graph_signals=graph_signals,
    )

    artifact_path = get_approved_model_artifact(db, "lending_anomaly")
    result = score_with_fusion(
        task_name="lending_anomaly",
        domain="lending",
        features=features,
        graph_indicators=graph_signals["indicators"],
        artifact_path=artifact_path,
    )

    graph.ingest_loan(
        tenant_id=tenant_id,
        application_id=event.application_id,
        applicant_token=event.applicant_token,
        device_token=event.device_token,
        bank_account_token=event.bank_account_token,
        introducer_token=event.introducer_token,
        requested_amount=event.requested_amount,
        timestamp=event.application_timestamp,
    )

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    assessment = RiskAssessmentRecord(
        tenant_id=tenant_id,
        domain="lending",
        entity_id=event.application_id,
        subject_token=event.applicant_token,
        risk_score=result["risk_score"],
        risk_band=result["risk_band"],
        model_probability=result["model_probability"],
        anomaly_score=result["anomaly_score"],
        graph_risk_indicators=result["graph_risk_indicators"],
        matched_rules=result["matched_rules"],
        explanation=result["explanation"],
        model_version=result["model_version"],
        recommended_next_step=result["recommended_next_step"],
        latency_ms=latency_ms,
    )
    db.add(assessment)
    db.flush()

    case = _maybe_create_case(
        db,
        tenant_id=tenant_id,
        domain="lending",
        assessment=assessment,
        title=f"Lending Anomaly Alert: {event.application_id} ({event.loan_type})",
        created_by=actor_id,
    )
    db.commit()
    db.refresh(assessment)

    RISK_SCORING_COUNT.labels(domain="lending", risk_band=assessment.risk_band).inc()
    RISK_SCORING_LATENCY.labels(domain="lending").observe(latency_ms / 1000.0)

    return {
        "assessment_id": assessment.assessment_id,
        "tenant_id": tenant_id,
        "domain": "lending",
        "entity_id": assessment.entity_id,
        "subject_token": assessment.subject_token,
        "risk_score": assessment.risk_score,
        "risk_band": assessment.risk_band,
        "model_probability": assessment.model_probability,
        "anomaly_score": assessment.anomaly_score,
        "graph_risk_indicators": assessment.graph_risk_indicators,
        "matched_rules": assessment.matched_rules,
        "explanation": assessment.explanation,
        "model_version": assessment.model_version,
        "assessment_timestamp": assessment.assessment_timestamp,
        "recommended_next_step": assessment.recommended_next_step,
        "case_id": case.case_id if case else None,
        "latency_ms": latency_ms,
    }
