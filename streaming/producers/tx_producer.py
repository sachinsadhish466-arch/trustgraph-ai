"""Transaction event producer for Redpanda/Kafka or in-process streaming bus."""

import asyncio
from typing import Any

from streaming.pipeline import get_streaming_pipeline


async def publish_batch(tenant_id: str, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Publish a batch of transaction events through the streaming pipeline."""
    pipeline = get_streaming_pipeline()
    results = []
    for p in payloads:
        results.append(await pipeline.publish_transaction_event(tenant_id, p))
    return results


def publish_batch_sync(tenant_id: str, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return asyncio.run(publish_batch(tenant_id, payloads))
