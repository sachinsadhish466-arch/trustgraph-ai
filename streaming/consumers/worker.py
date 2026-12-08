"""Standalone Redpanda/Kafka transaction consumer worker with risk publishing and DLQ."""

import asyncio
import json

from backend.core.config import get_settings
from backend.core.database import SessionLocal, init_db
from backend.core.logging import configure_logging, get_logger
from graph.store import get_graph_store
from streaming.pipeline import get_streaming_pipeline

logger = get_logger(__name__)


async def run_kafka_consumer_worker() -> None:
    """Consume banking transaction events from Kafka/Redpanda and publish risk assessments."""
    settings = get_settings()
    configure_logging(settings.log_level)
    init_db()

    db = SessionLocal()
    try:
        get_graph_store().sync_from_db(db, settings.default_tenant_id)
    finally:
        db.close()

    if not settings.kafka_enabled:
        logger.info("KAFKA_ENABLED is false; streaming worker standing by in in-process mode.")
        return

    from aiokafka import AIOKafkaConsumer, AIOKafkaProducer

    consumer = AIOKafkaConsumer(
        settings.kafka_tx_topic,
        bootstrap_servers=settings.kafka_bootstrap_servers,
        group_id="trustgraph-risk-workers",
        auto_offset_reset="earliest",
    )
    producer = AIOKafkaProducer(bootstrap_servers=settings.kafka_bootstrap_servers)
    pipeline = get_streaming_pipeline()

    await consumer.start()
    await producer.start()
    logger.info(f"Kafka consumer worker listening on {settings.kafka_tx_topic}")
    try:
        async for msg in consumer:
            try:
                envelope = json.loads(msg.value.decode("utf-8"))
                tenant_id = envelope.get("tenant_id", settings.default_tenant_id)
                payload = envelope.get("payload", envelope)
                outcome = await pipeline.process_raw_transaction_event(tenant_id=tenant_id, payload=payload)
                target_topic = (
                    settings.kafka_dlq_topic if outcome.get("status") == "DLQ" else settings.kafka_risk_topic
                )
                await producer.send_and_wait(target_topic, json.dumps(outcome, default=str).encode("utf-8"))
            except Exception as exc:
                logger.exception(f"Worker message error: {exc}")
    finally:
        await consumer.stop()
        await producer.stop()


if __name__ == "__main__":
    asyncio.run(run_kafka_consumer_worker())
