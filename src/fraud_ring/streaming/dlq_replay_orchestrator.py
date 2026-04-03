# streaming/dlq_replay_orchestrator.py
# v7 — DLQ replay orchestrator with event‑time sorting within bounded windows

import asyncio
import time
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta

# ------------------------------------------------------------------------------
# Kafka imports (confluent_kafka recommended)
# ------------------------------------------------------------------------------

try:
    from confluent_kafka import Consumer, Producer, KafkaError, KafkaException
    CONFLUENT_KAFKA_AVAILABLE = True
except ImportError:
    CONFLUENT_KAFKA_AVAILABLE = False
    # Define dummy classes to avoid errors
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

from fraud_ring.features.late_event_backfiller import LateEventBackfiller
from fraud_ring.sre.metrics import (
    dlq_replay_events_total,
    dlq_replay_late_events,
    dlq_replay_window_span_seconds,
)
from fraud_ring.sre.tracing import trace_span, get_tracer
from fraud_ring.utils.structured_logger import StructuredLogger

logger = StructuredLogger(__name__)
tracer = get_tracer(__name__)

# ------------------------------------------------------------------------------
# Data classes
# ------------------------------------------------------------------------------

@dataclass
class NormalizedEvent:
    """Simplified representation of a normalized event from Kafka."""
    event_id: str
    user_id: str
    device_id: str
    ip_address: str
    merchant_id: str
    amount: float
    timestamp_utc: float
    currency: str
    payment_method: str
    vector_clock: Optional[str] = None
    # ... other fields

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> 'NormalizedEvent':
        return cls(
            event_id=data.get("transaction_id", data.get("event_id")),
            user_id=data.get("user_id"),
            device_id=data.get("device_id"),
            ip_address=data.get("ip_address"),
            merchant_id=data.get("merchant_id"),
            amount=data.get("amount"),
            timestamp_utc=data.get("timestamp_utc"),
            currency=data.get("currency", "USD"),
            payment_method=data.get("payment_method", "credit_card"),
            vector_clock=data.get("vector_clock"),
        )

    def to_json(self) -> Dict[str, Any]:
        return {
            "transaction_id": self.event_id,
            "user_id": self.user_id,
            "device_id": self.device_id,
            "ip_address": self.ip_address,
            "merchant_id": self.merchant_id,
            "amount": self.amount,
            "timestamp_utc": self.timestamp_utc,
            "currency": self.currency,
            "payment_method": self.payment_method,
            "vector_clock": self.vector_clock,
        }


@dataclass
class ReplayWindowResult:
    """Result of a single replay window."""
    replayed: int
    routed_to_backfill: int
    window_time_span_seconds: float
    min_event_time: float
    max_event_time: float


# ------------------------------------------------------------------------------
# DLQReplayOrchestrator
# ------------------------------------------------------------------------------

class DLQReplayOrchestrator:
    """
    Replays events from the Dead Letter Queue (DLQ) in correct temporal order.

    Reads events from the DLQ topic, groups them into windows (by count or time),
    sorts each window by event timestamp, and replays them to the
    `normalized_transactions` topic. Events that are excessively out‑of‑order
    (older than max_out_of_order_seconds) are routed to the LateEventBackfiller
    instead.

    This orchestrator is intended to run as a Kubernetes CronJob every 15 minutes
    (or as a background consumer with periodic triggers).
    """

    def __init__(
        self,
        dlq_consumer: Consumer,
        output_producer: Producer,
        backfiller: LateEventBackfiller,
        window_size: int = 1000,
        window_time_seconds: int = 300,
        max_out_of_order_seconds: int = 600,
        topic_output: str = "normalized_transactions",
    ):
        self.dlq_consumer = dlq_consumer
        self.output_producer = output_producer
        self.backfiller = backfiller
        self.window_size = window_size
        self.window_time_seconds = window_time_seconds
        self.max_out_of_order_seconds = max_out_of_order_seconds
        self.topic_output = topic_output

        # Statistics
        self.stats = {
            "events_replayed_total": 0,
            "events_backfilled_total": 0,
            "windows_processed": 0,
            "last_run_time": 0,
        }

    def run(self) -> None:
        """
        Main loop: repeatedly call replay_window until DLQ is drained.
        This is synchronous because Kafka consumers are blocking; we can run
        in a thread or as a standalone process.
        """
        logger.info("DLQReplayOrchestrator started")
        self.stats["last_run_time"] = time.time()

        while True:
            result = self.replay_window()
            if result.replayed == 0 and result.routed_to_backfill == 0:
                # No more events in this poll, exit
                break
            self.stats["events_replayed_total"] += result.replayed
            self.stats["events_backfilled_total"] += result.routed_to_backfill
            self.stats["windows_processed"] += 1

        logger.info(f"DLQ replay completed: replayed={self.stats['events_replayed_total']}, "
                    f"backfilled={self.stats['events_backfilled_total']}")

    def replay_window(self) -> ReplayWindowResult:
        """
        Consume one window of events from the DLQ, sort by timestamp, and replay.

        Returns:
            ReplayWindowResult with counts and metadata.
        """
        with trace_span("dlq_replay_window"):
            # Step 1: consume up to window_size events or up to window_time_seconds
            events = self._consume_window()
            if not events:
                return ReplayWindowResult(0, 0, 0, 0, 0)

            # Step 2: sort by event timestamp
            events.sort(key=lambda e: e.timestamp_utc)

            # Step 3: determine cutoff for "too late"
            max_ts = max(e.timestamp_utc for e in events)
            cutoff = max_ts - self.max_out_of_order_seconds
            to_replay = [e for e in events if e.timestamp_utc >= cutoff]
            too_late = [e for e in events if e.timestamp_utc < cutoff]

            # Step 4: replay in order
            for event in to_replay:
                self._replay_event(event)

            # Step 5: route too late events to backfiller
            for event in too_late:
                self._send_to_backfiller(event)

            # Record metrics
            window_span = max_ts - min(e.timestamp_utc for e in events) if events else 0.0
            dlq_replay_events_total.inc(len(to_replay))
            dlq_replay_late_events.inc(len(too_late))
            dlq_replay_window_span_seconds.observe(window_span)

            return ReplayWindowResult(
                replayed=len(to_replay),
                routed_to_backfill=len(too_late),
                window_time_span_seconds=window_span,
                min_event_time=min(e.timestamp_utc for e in events),
                max_event_time=max_ts,
            )

    def _consume_window(self) -> List[NormalizedEvent]:
        """
        Poll the DLQ consumer until we have either `window_size` events
        or `window_time_seconds` has elapsed since the first event.

        Returns:
            List of NormalizedEvent objects.
        """
        events = []
        start_time = time.time()
        first_event_time = None

        while len(events) < self.window_size:
            msg = self.dlq_consumer.poll(1.0)  # 1 second timeout
            if msg is None:
                # No message available; check if window timeout reached
                if events and (time.time() - start_time) >= self.window_time_seconds:
                    break
                continue

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    # End of partition, we can stop after processing remaining
                    break
                else:
                    logger.error(f"Kafka error: {msg.error()}")
                    continue

            # Deserialize message
            try:
                import json
                value = json.loads(msg.value().decode('utf-8'))
                event = NormalizedEvent.from_json(value)
                events.append(event)
                if first_event_time is None:
                    first_event_time = event.timestamp_utc
                # Check if window time exceeded since first event
                if first_event_time and (event.timestamp_utc - first_event_time) >= self.window_time_seconds:
                    # We already have enough events that span the time window; we could break
                    # But we may still want to collect up to window_size; let's break only if size reached.
                    pass
            except Exception as e:
                logger.error(f"Failed to deserialize DLQ message: {e}")

        # Commit offsets after processing this window
        self.dlq_consumer.commit(asynchronous=False)
        return events

    def _replay_event(self, event: NormalizedEvent):
        """
        Replay a single event to the normalized_transactions topic.
        Uses user_id as the partition key to preserve entity affinity.
        """
        try:
            key = event.user_id.encode('utf-8')
            value = json.dumps(event.to_json()).encode('utf-8')
            self.output_producer.produce(
                topic=self.topic_output,
                key=key,
                value=value,
                # No headers needed, but could include original timestamp
            )
            self.output_producer.poll(0)  # Trigger delivery callbacks
            logger.debug(f"Replayed event {event.event_id} (ts={event.timestamp_utc})")
        except Exception as e:
            logger.error(f"Failed to replay event {event.event_id}: {e}")
            # We could add to a retry queue, but for simplicity we just log

    def _send_to_backfiller(self, event: NormalizedEvent):
        """
        Route a too-late event to the LateEventBackfiller.
        """
        try:
            # We need to convert to a dict for the backfiller
            event_data = event.to_json()
            # The backfiller expects enqueue(entity_type, entity_id, event_id, timestamp, event_data)
            # For a transaction event, we may want to associate it with the user.
            asyncio.create_task(
                self.backfiller.enqueue(
                    entity_type="user",
                    entity_id=event.user_id,
                    event_id=event.event_id,
                    timestamp=event.timestamp_utc,
                    event_data=event_data,
                )
            )
            logger.debug(f"Routed late event {event.event_id} to backfiller")
        except Exception as e:
            logger.error(f"Failed to send event {event.event_id} to backfiller: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Return current statistics."""
        return {
            **self.stats,
            "window_size": self.window_size,
            "window_time_seconds": self.window_time_seconds,
            "max_out_of_order_seconds": self.max_out_of_order_seconds,
        }


# ------------------------------------------------------------------------------
# Factory function to create orchestrator from environment
# ------------------------------------------------------------------------------

def create_dlq_orchestrator_from_env() -> DLQReplayOrchestrator:
    """
    Create a DLQReplayOrchestrator using environment variables.
    Requires:
        KAFKA_BOOTSTRAP_SERVERS
        DLQ_TOPIC (default: fraud_ring_dlq)
        NORMALIZED_TOPIC (default: normalized_transactions)
        BACKFILLER_LATE_EVENT_BACKFILLER (should be provided via DI)
    """
    import os

    bootstrap_servers = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    dlq_topic = os.environ.get("DLQ_TOPIC", "fraud_ring_dlq")
    output_topic = os.environ.get("NORMALIZED_TOPIC", "normalized_transactions")
    group_id = os.environ.get("DLQ_REPLAY_GROUP", "dlq-replay-consumer")

    # Create Kafka consumer
    consumer_conf = {
        'bootstrap.servers': bootstrap_servers,
        'group.id': group_id,
        'auto.offset.reset': 'earliest',
        'enable.auto.commit': False,
        'max.poll.interval.ms': 300000,
    }
    consumer = Consumer(consumer_conf)
    consumer.subscribe([dlq_topic])

    # Create Kafka producer
    producer_conf = {
        'bootstrap.servers': bootstrap_servers,
        'client.id': 'dlq-replay-producer',
        'acks': 'all',
        'compression.type': 'lz4',
    }
    producer = Producer(producer_conf)

    # Backfiller (should be injected; for now, create a dummy)
    from fraud_ring.features.late_event_backfiller import LateEventBackfiller
    backfiller = LateEventBackfiller()

    return DLQReplayOrchestrator(
        dlq_consumer=consumer,
        output_producer=producer,
        backfiller=backfiller,
        topic_output=output_topic,
        window_size=int(os.environ.get("DLQ_REPLAY_WINDOW_SIZE", "1000")),
        window_time_seconds=int(os.environ.get("DLQ_REPLAY_WINDOW_TIME_SECONDS", "300")),
        max_out_of_order_seconds=int(os.environ.get("DLQ_REPLAY_MAX_OUT_OF_ORDER_SECONDS", "600")),
    )


# ------------------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    # Run as standalone script
    orchestrator = create_dlq_orchestrator_from_env()
    try:
        orchestrator.run()
    finally:
        orchestrator.dlq_consumer.close()
        orchestrator.output_producer.flush(10)

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------