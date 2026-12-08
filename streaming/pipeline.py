"""Event-driven streaming pipeline with Kafka/Redpanda support and in-process async fallback."""

import asyncio
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from backend.core.config import get_settings
from backend.core.database import SessionLocal
from backend.core.logging import get_logger
from backend.core.metrics import INGESTION_EVENTS_TOTAL
from backend.domain.models import BankTransactionRecord
from backend.repositories.platform import record_dlq_event
from backend.schemas.events import BankTransactionEvent
from backend.services.scoring_service import score_banking_transaction

logger = get_logger(__name__)


@dataclass
class StreamStats:
    published: int = 0
    processed: int = 0
    duplicates_skipped: int = 0
    dlq_count: int = 0
    retries: int = 0
    recent_assessments: list[dict[str, Any]] = field(default_factory=list)


class StreamingEventPipeline:
    """Handles schema validation, idempotency, retries, DLQ, and scoring for streamed events."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.stats = StreamStats()
        self._kafka_producer = None

    async def publish_transaction_event(self, tenant_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Publish an event to Kafka/Redpanda (if enabled) and process through pipeline."""
        settings = get_settings()
        self.stats.published += 1

        if settings.kafka_enabled:
            try:
                from aiokafka import AIOKafkaProducer
                import json

                if self._kafka_producer is None:
                    self._kafka_producer = AIOKafkaProducer(
                        bootstrap_servers=settings.kafka_bootstrap_servers
                    )
                    await self._kafka_producer.start()
                await self._kafka_producer.send_and_wait(
                    settings.kafka_tx_topic,
                    json.dumps({"tenant_id": tenant_id, "payload": payload}).encode("utf-8"),
                )
            except Exception as exc:
                logger.warning(f"Kafka publish fallback to in-process bus: {exc}")

        return await self.process_raw_transaction_event(tenant_id=tenant_id, payload=payload)

    async def process_raw_transaction_event(
        self,
        *,
        tenant_id: str,
        payload: dict[str, Any],
        max_retries: int = 2,
    ) -> dict[str, Any]:
        """Validate -> Idempotency Check -> Enrich -> Score -> Graph Enrich -> Case -> DLQ on failure."""
        db = SessionLocal()
        try:
            try:
                event = BankTransactionEvent.model_validate(payload)
            except ValidationError as exc:
                err = "; ".join(f"{e['loc']}: {e['msg']}" for e in exc.errors())
                dlq = record_dlq_event(
                    db,
                    tenant_id=tenant_id,
                    domain="banking",
                    source="streaming",
                    raw_payload=payload,
                    error_message=err,
                )
                self.stats.dlq_count += 1
                INGESTION_EVENTS_TOTAL.labels(domain="banking", status="dlq").inc()
                return {"status": "DLQ", "dlq_id": dlq.dlq_id, "error": err}

            # Idempotent event processing
            existing = (
                db.query(BankTransactionRecord)
                .filter(
                    BankTransactionRecord.tenant_id == tenant_id,
                    BankTransactionRecord.transaction_id == event.transaction_id,
                )
                .first()
            )
            if existing is not None:
                self.stats.duplicates_skipped += 1
                INGESTION_EVENTS_TOTAL.labels(domain="banking", status="duplicate").inc()
                return {
                    "status": "DUPLICATE_SKIPPED",
                    "transaction_id": event.transaction_id,
                }

            attempt = 0
            last_error = ""
            while attempt <= max_retries:
                try:
                    assessment = score_banking_transaction(
                        db,
                        tenant_id=tenant_id,
                        event=event,
                        actor_id="stream-worker",
                        persist_event=True,
                    )
                    self.stats.processed += 1
                    self.stats.recent_assessments.insert(
                        0,
                        {
                            "transaction_id": event.transaction_id,
                            "assessment_id": assessment["assessment_id"],
                            "risk_score": assessment["risk_score"],
                            "risk_band": assessment["risk_band"],
                            "case_id": assessment["case_id"],
                        },
                    )
                    self.stats.recent_assessments = self.stats.recent_assessments[:25]
                    INGESTION_EVENTS_TOTAL.labels(domain="banking", status="processed").inc()
                    return {"status": "PROCESSED", "assessment": assessment}
                except Exception as exc:
                    attempt += 1
                    self.stats.retries += 1
                    last_error = str(exc)
                    db.rollback()
                    await asyncio.sleep(0.05)

            dlq = record_dlq_event(
                db,
                tenant_id=tenant_id,
                domain="banking",
                source="streaming",
                raw_payload=payload,
                error_message=last_error,
            )
            self.stats.dlq_count += 1
            INGESTION_EVENTS_TOTAL.labels(domain="banking", status="dlq").inc()
            return {"status": "DLQ", "dlq_id": dlq.dlq_id, "error": last_error}
        finally:
            db.close()


_pipeline: StreamingEventPipeline | None = None


def get_streaming_pipeline() -> StreamingEventPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = StreamingEventPipeline()
    return _pipeline
