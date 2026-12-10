"""Seed tenants, RBAC users, synthetic records, graph state, and initial scored cases."""

from backend.core.database import SessionLocal, init_db
from backend.domain.models import BankTransactionRecord, InsuranceClaimRecord, LoanApplicationRecord, RiskAssessmentRecord
from backend.schemas.events import BankTransactionEvent, InsuranceClaimEvent, LoanApplicationEvent
from backend.services.scoring_service import (
    score_banking_transaction,
    score_insurance_claim,
    score_loan_application,
)
from database.seed.seeder import seed_synthetic_datasets, seed_tenants_and_users
from graph.store import get_graph_store
from ml.training.registry import sync_registry_from_summary


def main() -> None:
    init_db()
    db = SessionLocal()
    try:
        tenant_id = seed_tenants_and_users(db)
        inserted = seed_synthetic_datasets(db, tenant_id=tenant_id)
        sync_registry_from_summary(db)
        get_graph_store().sync_from_db(db, tenant_id)

        # Score a representative sample of seeded events if no assessments exist yet so cases & dashboards are populated
        if db.query(RiskAssessmentRecord).filter(RiskAssessmentRecord.tenant_id == tenant_id).count() == 0:
            # Score latest 40 transactions (mix of legit + fraud), 25 claims, 20 loans
            txs = (
                db.query(BankTransactionRecord)
                .filter(BankTransactionRecord.tenant_id == tenant_id)
                .order_by(BankTransactionRecord.timestamp.desc())
                .limit(40)
                .all()
            )
            for t in reversed(txs):
                evt = BankTransactionEvent(
                    transaction_id=t.transaction_id,
                    timestamp=t.timestamp,
                    sender_account_token=t.sender_account_token,
                    receiver_account_token=t.receiver_account_token,
                    amount=t.amount,
                    currency=t.currency,
                    transaction_type=t.transaction_type,
                    payment_channel=t.payment_channel,
                    merchant_token=t.merchant_token,
                    device_token=t.device_token,
                    ip_token=t.ip_token,
                    beneficiary_age=t.beneficiary_age,
                    transaction_status=t.transaction_status,
                )
                score_banking_transaction(db, tenant_id=tenant_id, event=evt, persist_event=False)

            claims = (
                db.query(InsuranceClaimRecord)
                .filter(InsuranceClaimRecord.tenant_id == tenant_id)
                .order_by(InsuranceClaimRecord.submission_date.desc())
                .limit(25)
                .all()
            )
            for c in reversed(claims):
                cevt = InsuranceClaimEvent(
                    claim_id=c.claim_id,
                    policy_token=c.policy_token,
                    claimant_token=c.claimant_token,
                    provider_token=c.provider_token,
                    agent_token=c.agent_token,
                    claim_type=c.claim_type,
                    claim_amount=c.claim_amount,
                    policy_start_date=c.policy_start_date,
                    incident_date=c.incident_date,
                    submission_date=c.submission_date,
                    payment_account_token=c.payment_account_token,
                    supporting_document_hashes=c.supporting_document_hashes or [],
                    claim_status=c.claim_status,
                )
                score_insurance_claim(db, tenant_id=tenant_id, event=cevt, persist_event=False)

            loans = (
                db.query(LoanApplicationRecord)
                .filter(LoanApplicationRecord.tenant_id == tenant_id)
                .order_by(LoanApplicationRecord.application_timestamp.desc())
                .limit(20)
                .all()
            )
            for ln in reversed(loans):
                levt = LoanApplicationEvent(
                    application_id=ln.application_id,
                    applicant_token=ln.applicant_token,
                    loan_type=ln.loan_type,
                    requested_amount=ln.requested_amount,
                    income_band=ln.income_band,
                    application_timestamp=ln.application_timestamp,
                    device_token=ln.device_token,
                    bank_account_token=ln.bank_account_token,
                    introducer_token=ln.introducer_token,
                    document_hashes=ln.document_hashes or [],
                )
                score_loan_application(db, tenant_id=tenant_id, event=levt, persist_event=False)

        print(f"Seed complete for tenant={tenant_id}: {inserted}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
