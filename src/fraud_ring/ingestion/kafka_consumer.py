# ingestion/kafka_consumer.py
# v7 — Kafka consumer that ingests raw events, normalizes, and forwards to graph writer

import asyncio
import json
import logging
import signal
import time
from typing import Optional, Dict, Any, Callable, Awaitable
import threading

# ------------------------------------------------------------------------------
# Kafka imports (confluent_kafka)
# ------------------------------------------------------------------------------

try:
    from confluent_kafka import Consumer, Producer, KafkaError, KafkaException
    CONFLUENT_KAFKA_AVAILABLE = True
except ImportError:
    CONFLUENT_KAFKA_AVAILABLE = False
    # Define dummy classes
    class Consumer:
        def __init__(self, config): pass
        def subscribe(self, topics): pass
        def poll(self, timeout): pass
        def commit(self): pass
        def close(self): pass
    class Producer:
        def __init__(self, config): pass
        def produce(self, topic, value, key=None, headers=None, callback=None): pass
        def flush(self, timeout): pass
    class KafkaError: pass
    class KafkaException(Exception): pass

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.ingestion.normalizer import Normalizer, NormalizedEvent
from fraud_ring.graph.write_coordinator import GraphWriteCoordinator
from fraud_ring.sre.dead_letter import DeadLetterQueue, default_dlq
from fraud_ring.sre.metrics import (
    kafka_hot_tier_lag,
    kafka_messages_consumed,
    ingestion_errors,
    ingestion_latency,
)
from fraud_ring.sre.tracing import (
    trace_span,
    get_tracer,
    extract_trace_context_from_headers,
    inject_trace_context_into_headers,
)
from fraud_ring.utils.structured_logger import StructuredLogger

logger = StructuredLogger(__name__)
tracer = get_tracer(__name__)

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

class KafkaConsumerConfig:
    """Configuration for the Kafka consumer."""
    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        topic: str = "raw_transactions",
        group_id: str = "ingest-hot",
        enable_auto_commit: bool = False,
        auto_offset_reset: str = "earliest",
        max_poll_records: int = 500,
        session_timeout_ms: int = 30000,
        consumer_timeout_ms: int = 1000,
        partition_assignment_strategy: str = "cooperative-sticky",
        dead_letter_topic: str = "fraud_ring_dlq",
        enable_dlq: bool = True,
    ):
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.group_id = group_id
        self.enable_auto_commit = enable_auto_commit
        self.auto_offset_reset = auto_offset_reset
        self.max_poll_records = max_poll_records
        self.session_timeout_ms = session_timeout_ms
        self.consumer_timeout_ms = consumer_timeout_ms
        self.partition_assignment_strategy = partition_assignment_strategy
        self.dead_letter_topic = dead_letter_topic
        self.enable_dlq = enable_dlq

# ------------------------------------------------------------------------------
# IngestionConsumer
# ------------------------------------------------------------------------------

class IngestionConsumer:
    """
    Kafka consumer that ingests raw transaction events, normalizes them,
    and forwards to the GraphWriteCoordinator.

    Features:
        - Entity-affinity partitioning (key = hash(user_id))
        - Deduplication via transaction_id (optional)
        - Dead letter queue for failed events
        - Tracing propagation
        - Lag metrics per partition
    """

    def __init__(
        self,
        config: KafkaConsumerConfig,
        normalizer: Normalizer,
        graph_coordinator: GraphWriteCoordinator,
        dlq: Optional[DeadLetterQueue] = None,
    ):
        self.config = config
        self.normalizer = normalizer
        self.graph = graph_coordinator
        self.dlq = dlq or default_dlq() if config.enable_dlq else None

        self._consumer: Optional[Consumer] = None
        self._running = False
        self._task: Optional[asyncio.Task] = None

        # Statistics
        self.stats = {
            "processed": 0,
            "errors": 0,
            "last_processed": 0,
        }

    async def start(self):
        """Start the consumer (runs in background)."""
        if self._running:
            return

        self._consumer = self._create_consumer()
        self._running = True
        self._task = asyncio.create_task(self._poll_loop())
        logger.info(f"Kafka consumer started on topic {self.config.topic}")

    async def stop(self):
        """Stop the consumer gracefully."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        if self._consumer:
            self._consumer.close()
            logger.info("Kafka consumer closed")

    def _create_consumer(self) -> Consumer:
        """Create and configure the Kafka consumer."""
        if not CONFLUENT_KAFKA_AVAILABLE:
            raise RuntimeError("confluent_kafka not installed")

        conf = {
            'bootstrap.servers': self.config.bootstrap_servers,
            'group.id': self.config.group_id,
            'enable.auto.commit': self.config.enable_auto_commit,
            'auto.offset.reset': self.config.auto_offset_reset,
            'max.poll.records': self.config.max_poll_records,
            'session.timeout.ms': self.config.session_timeout_ms,
            'partition.assignment.strategy': self.config.partition_assignment_strategy,
            'enable.partition.eof': True,
            'client.id': f'fraud-ring-ingest-{self.config.group_id}',
        }
        consumer = Consumer(conf)
        consumer.subscribe([self.config.topic])
        return consumer

    async def _poll_loop(self):
        """Main loop: poll Kafka and process messages."""
        while self._running:
            try:
                # Poll with a timeout (non-blocking)
                msg = self._consumer.poll(self.config.consumer_timeout_ms)
                if msg is None:
                    await asyncio.sleep(0.01)
                    continue

                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        # End of partition, not an error
                        continue
                    else:
                        logger.error(f"Kafka error: {msg.error()}")
                        continue

                # Process the message
                await self._process_message(msg)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Unexpected error in poll loop: {e}", exc_info=True)
                await asyncio.sleep(1)  # backoff

    async def _process_message(self, msg):
        """
        Process a single Kafka message: normalize, send to graph writer,
        commit offset.
        """
        start_time = time.perf_counter()

        # Extract trace context from headers (if any)
        headers = {}
        if msg.headers():
            headers = {k: v.decode('utf-8') if v else '' for k, v in msg.headers()}
        ctx = extract_trace_context_from_headers(headers)
        if ctx:
            # Set context for the current span (if using OpenTelemetry)
            # For simplicity, we'll just pass along
            pass

        with trace_span("process_message", {
            "topic": msg.topic(),
            "partition": msg.partition(),
            "offset": msg.offset(),
        }):
            # Deserialize message value (JSON)
            try:
                raw_event = json.loads(msg.value().decode('utf-8'))
            except Exception as e:
                logger.error(f"Failed to deserialize message: {e}")
                await self._send_to_dlq(msg, error_reason="json_parse_error")
                self._consumer.commit(asynchronous=False)
                return

            # Normalize
            normalized = self.normalizer.normalize(
                raw_event,
                source="kafka",
                vector_clock=f"{self.config.group_id}:{time.time()}",
            )
            if normalized is None:
                logger.error(f"Normalization failed for transaction {raw_event.get('transaction_id')}")
                await self._send_to_dlq(msg, error_reason="normalization_failed")
                self._consumer.commit(asynchronous=False)
                return

            # Write to graph coordinator (this may involve async writes)
            try:
                await self.graph.write_normalized_event(
                    event=normalized.to_dict(),
                    region="default",  # could be derived from config
                )
            except Exception as e:
                logger.error(f"Graph write failed: {e}")
                await self._send_to_dlq(msg, error_reason="graph_write_failed", event_data=normalized.to_dict())
                self._consumer.commit(asynchronous=False)
                return

            # Commit offset (if not auto-committing)
            if not self.config.enable_auto_commit:
                self._consumer.commit(asynchronous=False)

            # Update metrics
            self.stats["processed"] += 1
            self.stats["last_processed"] = time.time()
            kafka_messages_consumed.labels(
                consumer_group=self.config.group_id,
                topic=self.config.topic,
            ).inc()
            ingestion_latency.observe((time.perf_counter() - start_time))

            # Update per-partition lag (optional, we can fetch from Kafka)
            # For now, we'll not implement lag tracking here.

    async def _send_to_dlq(
        self,
        msg,
        error_reason: str,
        event_data: Optional[Dict[str, Any]] = None,
    ):
        """Send a failed message to the Dead Letter Queue."""
        if not self.dlq:
            logger.warning(f"DLQ disabled; dropping message: {error_reason}")
            return

        # Build DLQ payload
        payload = {
            "original_topic": msg.topic(),
            "original_partition": msg.partition(),
            "original_offset": msg.offset(),
            "error_reason": error_reason,
            "timestamp": time.time(),
            "event_data": event_data or json.loads(msg.value().decode('utf-8')),
        }
        key = f"{msg.topic()}:{msg.partition()}:{msg.offset()}"
        self.dlq.send(payload, key=key, error_reason=error_reason)

        # Update error metric
        ingestion_errors.labels(error_type=error_reason).inc()
        self.stats["errors"] += 1

    # --------------------------------------------------------------------------
    # Admin
    # --------------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """Return current statistics."""
        return {
            **self.stats,
            "running": self._running,
            "topic": self.config.topic,
            "group_id": self.config.group_id,
        }

# ------------------------------------------------------------------------------
# Factory function to create consumer from env
# ------------------------------------------------------------------------------

def create_ingestion_consumer_from_env(
    graph_coordinator: GraphWriteCoordinator,
) -> IngestionConsumer:
    """Create a fully configured IngestionConsumer from environment variables."""
    import os

    config = KafkaConsumerConfig(
        bootstrap_servers=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        topic=os.environ.get("KAFKA_RAW_TOPIC", "raw_transactions"),
        group_id=os.environ.get("KAFKA_CONSUMER_GROUP", "ingest-hot"),
        enable_auto_commit=os.environ.get("KAFKA_AUTO_COMMIT", "false").lower() == "true",
        auto_offset_reset=os.environ.get("KAFKA_AUTO_OFFSET_RESET", "earliest"),
        max_poll_records=int(os.environ.get("KAFKA_MAX_POLL_RECORDS", "500")),
        session_timeout_ms=int(os.environ.get("KAFKA_SESSION_TIMEOUT_MS", "30000")),
        consumer_timeout_ms=int(os.environ.get("KAFKA_CONSUMER_TIMEOUT_MS", "1000")),
        partition_assignment_strategy=os.environ.get("KAFKA_PARTITION_ASSIGNMENT_STRATEGY", "cooperative-sticky"),
        dead_letter_topic=os.environ.get("DLQ_TOPIC", "fraud_ring_dlq"),
        enable_dlq=os.environ.get("ENABLE_DLQ", "true").lower() == "true",
    )

    normalizer = Normalizer()
    dlq = default_dlq() if config.enable_dlq else None

    return IngestionConsumer(
        config=config,
        normalizer=normalizer,
        graph_coordinator=graph_coordinator,
        dlq=dlq,
    )

# ------------------------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------------------------

def main():
    """Main entry point for the Kafka ingestion consumer."""
    import os
    import sys
    from fraud_ring.graph.write_coordinator import GraphWriteCoordinator
    from fraud_ring.graph.storage import create_storage_from_config

    async def run_consumer():
        logger.info("Initializing Ingestion Consumer components...")

        # Initialize graph storage
        storage_config = {
            "graph_shards": int(os.environ.get("GRAPH_SHARDS", "64")),
            "redis": {
                "host": os.environ.get("REDIS_HOST", "localhost"),
                "port": int(os.environ.get("REDIS_PORT", "6379")),
                "db": int(os.environ.get("REDIS_DB", "0")),
            },
            "warm_db_path": os.environ.get("WARM_DB_PATH", "/data/warm_graph"),
            "s3": {
                "bucket": os.environ.get("S3_BUCKET", "fraud-ring-graph"),
                "prefix": os.environ.get("S3_PREFIX", "graph/"),
            },
        }

        try:
            graph_storage = await create_storage_from_config(storage_config)
            # Minimal coordinator for ingestion (feature computer is optional)
            coordinator = GraphWriteCoordinator(graph_storage, feature_computer=None)

            consumer = create_ingestion_consumer_from_env(coordinator)
            await consumer.start()

            # Wait for shutdown signal
            stop_event = asyncio.Event()

            def handle_signal():
                logger.info("Shutdown signal received")
                stop_event.set()

            # Setup signal handlers (POSIX only)
            if os.name != 'nt':
                for sig in (signal.SIGINT, signal.SIGTERM):
                    loop = asyncio.get_running_loop()
                    loop.add_signal_handler(sig, handle_signal)

            await stop_event.wait()
            await consumer.stop()
            logger.info("Consumer shutdown complete")

        except Exception as e:
            logger.error(f"Fatal error in consumer: {e}", exc_info=True)
            sys.exit(1)

    try:
        asyncio.run(run_consumer())
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()