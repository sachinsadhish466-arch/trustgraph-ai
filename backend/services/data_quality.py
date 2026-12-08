"""Data validation, normalization, duplicate detection, and quality monitoring."""

import csv
import io
from typing import Any

from pydantic import ValidationError
from sqlalchemy.orm import Session

from backend.domain.models import (
    BankTransactionRecord,
    DataQualityReport,
    InsuranceClaimRecord,
    LoanApplicationRecord,
)
from backend.repositories.platform import record_dlq_event
from backend.schemas.events import (
    BankTransactionEvent,
    InsuranceClaimEvent,
    LoanApplicationEvent,
)


def validate_and_normalize_batch(
    db: Session,
    *,
    tenant_id: str,
    domain: str,
    raw_records: list[dict[str, Any]],
    source: str = "csv",
) -> dict[str, Any]:
    """Validate, normalize, deduplicate, and record data-quality metrics for batch ingestion."""
    total = len(raw_records)
    valid_events: list[Any] = []
    duplicates = 0
    schema_violations = 0
    null_violations = 0
    errors: list[dict[str, Any]] = []

    schema_cls = {
        "banking": BankTransactionEvent,
        "insurance": InsuranceClaimEvent,
        "lending": LoanApplicationEvent,
    }.get(domain)

    if schema_cls is None:
        raise ValueError(f"Unsupported domain: {domain}")

    seen_ids: set[str] = set()

    for idx, raw in enumerate(raw_records):
        # Count null violations on required fields
        if any(v is None or v == "" for k, v in raw.items() if k in ("transaction_id", "claim_id", "application_id", "amount", "claim_amount", "requested_amount")):
            null_violations += 1

        try:
            evt = schema_cls.model_validate(raw)
        except ValidationError as exc:
            schema_violations += 1
            err_msg = "; ".join(f"{e['loc']}: {e['msg']}" for e in exc.errors())
            errors.append({"row": idx, "error": err_msg})
            record_dlq_event(
                db,
                tenant_id=tenant_id,
                domain=domain,
                source=source,
                raw_payload=raw,
                error_message=err_msg,
            )
            continue

        # Duplicate detection within batch & database
        if domain == "banking":
            eid = evt.transaction_id
            exists = (
                eid in seen_ids
                or db.query(BankTransactionRecord)
                .filter(
                    BankTransactionRecord.tenant_id == tenant_id,
                    BankTransactionRecord.transaction_id == eid,
                )
                .first()
                is not None
            )
        elif domain == "insurance":
            eid = evt.claim_id
            exists = (
                eid in seen_ids
                or db.query(InsuranceClaimRecord)
                .filter(
                    InsuranceClaimRecord.tenant_id == tenant_id,
                    InsuranceClaimRecord.claim_id == eid,
                )
                .first()
                is not None
            )
        else:
            eid = evt.application_id
            exists = (
                eid in seen_ids
                or db.query(LoanApplicationRecord)
                .filter(
                    LoanApplicationRecord.tenant_id == tenant_id,
                    LoanApplicationRecord.application_id == eid,
                )
                .first()
                is not None
            )

        if exists:
            duplicates += 1
            continue

        seen_ids.add(eid)
        valid_events.append(evt)

    quality_score = round((len(valid_events) / total) * 100.0, 2) if total > 0 else 100.0

    report = DataQualityReport(
        tenant_id=tenant_id,
        domain=domain,
        total_records=total,
        valid_records=len(valid_events),
        duplicate_records=duplicates,
        null_violations=null_violations,
        schema_violations=schema_violations,
        quality_score=quality_score,
        details={"source": source, "sample_errors": errors[:10]},
    )
    db.add(report)
    db.commit()
    db.refresh(report)

    return {
        "report_id": report.report_id,
        "total_records": total,
        "valid_events": valid_events,
        "valid_count": len(valid_events),
        "duplicate_count": duplicates,
        "schema_violations": schema_violations,
        "null_violations": null_violations,
        "quality_score": quality_score,
        "errors": errors[:20],
    }


def parse_csv_bytes(content: bytes) -> list[dict[str, Any]]:
    """Parse UTF-8 CSV bytes into normalized raw dictionaries."""
    text = content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    rows: list[dict[str, Any]] = []
    for row in reader:
        cleaned: dict[str, Any] = {}
        for k, v in row.items():
            if k is None:
                continue
            key = k.strip()
            val = v.strip() if isinstance(v, str) else v
            if val == "":
                cleaned[key] = None
            elif key in ("supporting_document_hashes", "document_hashes") and isinstance(val, str):
                cleaned[key] = [x.strip() for x in val.split(";") if x.strip()]
            else:
                cleaned[key] = val
        rows.append(cleaned)
    return rows
