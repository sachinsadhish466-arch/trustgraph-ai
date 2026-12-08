"""Database seeder for tenants, RBAC demo users, and synthetic vertical datasets."""

from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.domain.models import (
    BankTransactionRecord,
    DataQualityReport,
    InsuranceClaimRecord,
    LoanApplicationRecord,
    Tenant,
    User,
)
from backend.security.auth import hash_password
from backend.security.rbac import (
    ROLE_ADMINISTRATOR,
    ROLE_AUDITOR,
    ROLE_COMPLIANCE_REVIEWER,
    ROLE_FRAUD_ANALYST,
    ROLE_RISK_MANAGER,
    ROLE_SENIOR_INVESTIGATOR,
)
from database.seed.generators import (
    generate_banking_dataset,
    generate_insurance_claims_dataset,
    generate_lending_dataset,
)

DEMO_USERS = [
    ("admin@trustgraph.ai", "Aarav Mehta", ROLE_ADMINISTRATOR, "TrustGraph@Admin1"),
    ("analyst@trustgraph.ai", "Priya Nair", ROLE_FRAUD_ANALYST, "TrustGraph@Analyst1"),
    ("investigator@trustgraph.ai", "Rohan Kulkarni", ROLE_SENIOR_INVESTIGATOR, "TrustGraph@Investigator1"),
    ("riskmanager@trustgraph.ai", "Ananya Iyer", ROLE_RISK_MANAGER, "TrustGraph@RiskMgr1"),
    ("compliance@trustgraph.ai", "Vikram Desai", ROLE_COMPLIANCE_REVIEWER, "TrustGraph@Compliance1"),
    ("auditor@trustgraph.ai", "Neha Sharma", ROLE_AUDITOR, "TrustGraph@Auditor1"),
]


def seed_tenants_and_users(db: Session) -> str:
    """Ensure default tenant, secondary test tenant, and RBAC users exist."""
    settings = get_settings()
    tenant_id = settings.default_tenant_id

    for tid, name, industry in [
        (tenant_id, "Bharat Premier Bank & Financial Group", "MULTI_VERTICAL"),
        ("tenant-nbfc-demo-02", "Shakti NBFC & FinServ Ltd", "LENDING_INSURANCE"),
    ]:
        if not db.query(Tenant).filter(Tenant.tenant_id == tid).first():
            db.add(Tenant(tenant_id=tid, name=name, industry=industry))
    db.commit()

    for email, full_name, role, raw_pw in DEMO_USERS:
        if not db.query(User).filter(User.email == email).first():
            db.add(
                User(
                    tenant_id=tenant_id,
                    email=email,
                    full_name=full_name,
                    role=role,
                    password_hash=hash_password(raw_pw),
                )
            )
    # Also create one user in secondary tenant for isolation testing
    if not db.query(User).filter(User.email == "tenant2@trustgraph.ai").first():
        db.add(
            User(
                tenant_id="tenant-nbfc-demo-02",
                email="tenant2@trustgraph.ai",
                full_name="Tenant Two Analyst",
                role=ROLE_FRAUD_ANALYST,
                password_hash=hash_password("TrustGraph@Tenant2"),
            )
        )
    db.commit()
    return tenant_id


def seed_synthetic_datasets(
    db: Session,
    *,
    tenant_id: str,
    n_tx: int = 1200,
    n_claims: int = 600,
    n_loans: int = 600,
    seed: int = 42,
) -> dict[str, int]:
    """Seed synthetic records into the database if tables are empty for the tenant."""
    inserted = {"transactions": 0, "claims": 0, "loans": 0}

    existing_tx = db.query(BankTransactionRecord).filter(BankTransactionRecord.tenant_id == tenant_id).count()
    if existing_tx == 0:
        tx_df = generate_banking_dataset(n_transactions=n_tx, seed=seed)
        records = [
            BankTransactionRecord(
                tenant_id=tenant_id,
                transaction_id=row["transaction_id"],
                timestamp=row["timestamp"].to_pydatetime(),
                sender_account_token=row["sender_account_token"],
                receiver_account_token=row["receiver_account_token"],
                amount=float(row["amount"]),
                currency=row["currency"],
                transaction_type=row["transaction_type"],
                payment_channel=row["payment_channel"],
                merchant_token=row["merchant_token"],
                device_token=row["device_token"],
                ip_token=row["ip_token"],
                beneficiary_age=int(row["beneficiary_age"]),
                transaction_status=row["transaction_status"],
                is_fraud_label=int(row["is_fraud_label"]),
                fraud_pattern=row["fraud_pattern"],
                source="seed",
            )
            for row in tx_df.to_dict(orient="records")
        ]
        db.bulk_save_objects(records)
        db.add(
            DataQualityReport(
                tenant_id=tenant_id,
                domain="banking",
                total_records=len(records),
                valid_records=len(records),
                duplicate_records=0,
                null_violations=0,
                schema_violations=0,
                quality_score=100.0,
                details={"source": "seed_generator", "seed": seed},
            )
        )
        db.commit()
        inserted["transactions"] = len(records)

    existing_clm = db.query(InsuranceClaimRecord).filter(InsuranceClaimRecord.tenant_id == tenant_id).count()
    if existing_clm == 0:
        clm_df = generate_insurance_claims_dataset(n_claims=n_claims, seed=seed)
        records = [
            InsuranceClaimRecord(
                tenant_id=tenant_id,
                claim_id=row["claim_id"],
                policy_token=row["policy_token"],
                claimant_token=row["claimant_token"],
                provider_token=row["provider_token"],
                agent_token=row["agent_token"],
                claim_type=row["claim_type"],
                claim_amount=float(row["claim_amount"]),
                policy_start_date=row["policy_start_date"].to_pydatetime(),
                incident_date=row["incident_date"].to_pydatetime(),
                submission_date=row["submission_date"].to_pydatetime(),
                payment_account_token=row["payment_account_token"],
                supporting_document_hashes=list(row["supporting_document_hashes"]),
                claim_status=row["claim_status"],
                is_fraud_label=int(row["is_fraud_label"]),
                is_duplicate_label=int(row["is_duplicate_label"]),
                fraud_pattern=row["fraud_pattern"],
            )
            for row in clm_df.to_dict(orient="records")
        ]
        db.bulk_save_objects(records)
        db.add(
            DataQualityReport(
                tenant_id=tenant_id,
                domain="insurance",
                total_records=len(records),
                valid_records=len(records),
                duplicate_records=sum(1 for r in records if r.is_duplicate_label == 1),
                null_violations=0,
                schema_violations=0,
                quality_score=96.5,
                details={"source": "seed_generator", "seed": seed},
            )
        )
        db.commit()
        inserted["claims"] = len(records)

    existing_loans = db.query(LoanApplicationRecord).filter(LoanApplicationRecord.tenant_id == tenant_id).count()
    if existing_loans == 0:
        loan_df = generate_lending_dataset(n_apps=n_loans, seed=seed)
        records = [
            LoanApplicationRecord(
                tenant_id=tenant_id,
                application_id=row["application_id"],
                applicant_token=row["applicant_token"],
                loan_type=row["loan_type"],
                requested_amount=float(row["requested_amount"]),
                income_band=row["income_band"],
                application_timestamp=row["application_timestamp"].to_pydatetime(),
                device_token=row["device_token"],
                bank_account_token=row["bank_account_token"],
                introducer_token=row["introducer_token"],
                document_hashes=list(row["document_hashes"]),
                is_anomaly_label=int(row["is_anomaly_label"]),
                anomaly_pattern=row["anomaly_pattern"],
            )
            for row in loan_df.to_dict(orient="records")
        ]
        db.bulk_save_objects(records)
        db.add(
            DataQualityReport(
                tenant_id=tenant_id,
                domain="lending",
                total_records=len(records),
                valid_records=len(records),
                duplicate_records=0,
                null_violations=0,
                schema_violations=0,
                quality_score=99.0,
                details={"source": "seed_generator", "seed": seed},
            )
        )
        db.commit()
        inserted["loans"] = len(records)

    return inserted
