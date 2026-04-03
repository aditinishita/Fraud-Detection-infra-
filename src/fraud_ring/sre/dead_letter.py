# sre/dead_letter.py
# v7 — Dead Letter Queue (DLQ) management for failed events

import json
import logging
from dataclasses import dataclass
from typing import Optional, Dict, Any, Callable, Union
import time

# ------------------------------------------------------------------------------
# Kafka imports (confluent_kafka recommended)
# ------------------------------------------------------------------------------

try:
    from confluent_kafka import Producer, Consumer, KafkaError, KafkaException
    CONFLUENT_KAFKA_AVAILABLE = True
except ImportError:
    CONFLUENT_KAFKA_AVAILABLE = False
    # Define dummy classes to avoid errors
    class Producer:
        def __init__(self, config): pass
        def produce(self, topic, value, key=None, headers=None, callback=None): pass
        def poll(self, timeout): pass
        def flush(self, timeout=None): pass
    class Consumer:
        def __init__(self, config): pass
        def subscribe(self, topics): pass
        def poll(self, timeout): pass
        def close(self): pass
    KafkaError = type('KafkaError', (), {})
    KafkaException = Exception

# ------------------------------------------------------------------------------
# Metrics integration
# ------------------------------------------------------------------------------

try:
    from fraud_ring.sre.metrics import (
        dlq_messages_total,
        dlq_write_errors_total,
        dlq_consumer_lag
    )
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False
    def dlq_messages_total(*args, **kwargs): pass
    def dlq_write_errors_total(*args, **kwargs): pass
    def dlq_consumer_lag(*args, **kwargs): pass

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

@dataclass
class DeadLetterConfig:
    """Configuration for Dead Letter Queue."""
    topic: str = "fraud_ring_dlq"
    bootstrap_servers: str = "localhost:9092"
    producer_config: Optional[Dict[str, Any]] = None
    consumer_config: Optional[Dict[str, Any]] = None
    max_retries: int = 3
    retry_backoff_ms: int = 100

# ------------------------------------------------------------------------------
# DeadLetterQueue Producer
# ------------------------------------------------------------------------------

class DeadLetterQueue:
    """
    Dead Letter Queue handler for publishing failed events.

    This class provides a simple interface to send events to the DLQ Kafka topic.
    It handles serialization, retries, and metrics.
    """

    def __init__(self, config: DeadLetterConfig):
        self.config = config
        self._producer = None
        self._init_producer()

    def _init_producer(self):
        """Initialize Kafka producer."""
        if not CONFLUENT_KAFKA_AVAILABLE:
            logger.warning("confluent_kafka not available, DLQ will be simulated (no actual Kafka)")
            return

        producer_conf = {
            'bootstrap.servers': self.config.bootstrap_servers,
            'client.id': 'fraud-ring-dlq-producer',
            'acks': 'all',  # Wait for all replicas to acknowledge
            'retries': self.config.max_retries,
            'retry.backoff.ms': self.config.retry_backoff_ms,
            'enable.idempotence': True,  # Exactly-once semantics
            'compression.type': 'lz4',
            'message.max.bytes': 10485760,  # 10MB
        }
        if self.config.producer_config:
            producer_conf.update(self.config.producer_config)
        self._producer = Producer(producer_conf)

    def send(
        self,
        event: Dict[str, Any],
        key: Optional[str] = None,
        error_reason: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> bool:
        """
        Send an event to the DLQ.

        Args:
            event: The event data (will be JSON-serialized).
            key: Optional partition key (used for entity-affinity).
            error_reason: Reason why event was sent to DLQ (added to headers).
            headers: Additional headers.

        Returns:
            True if message was successfully queued (not necessarily delivered),
            False on failure.
        """
        if not CONFLUENT_KAFKA_AVAILABLE:
            logger.info(f"DLQ (simulated): {key} -> {event}")
            if METRICS_AVAILABLE:
                dlq_messages_total.labels(topic=self.config.topic, status="simulated").inc()
            return True

        if self._producer is None:
            logger.error("DLQ producer not initialized")
            return False

        # Prepare headers
        final_headers = []
        if headers:
            final_headers.extend([(k, v.encode('utf-8')) for k, v in headers.items()])
        if error_reason:
            final_headers.append(("error_reason", error_reason.encode('utf-8')))
        # Add timestamp
        final_headers.append(("dlq_timestamp", str(time.time()).encode('utf-8')))

        # Serialize value
        try:
            value_json = json.dumps(event, default=str).encode('utf-8')
        except Exception as e:
            logger.error(f"Failed to serialize event to JSON: {e}")
            if METRICS_AVAILABLE:
                dlq_write_errors_total.labels(topic=self.config.topic, error_type="serialization").inc()
            return False

        # Produce
        try:
            self._producer.produce(
                topic=self.config.topic,
                value=value_json,
                key=key.encode('utf-8') if key else None,
                headers=final_headers,
                callback=self._delivery_report
            )
            self._producer.poll(0)  # Trigger delivery callbacks
            if METRICS_AVAILABLE:
                dlq_messages_total.labels(topic=self.config.topic, status="queued").inc()
            return True
        except KafkaException as e:
            logger.error(f"Kafka error while sending to DLQ: {e}")
            if METRICS_AVAILABLE:
                dlq_write_errors_total.labels(topic=self.config.topic, error_type="kafka").inc()
            return False
        except Exception as e:
            logger.error(f"Unexpected error sending to DLQ: {e}")
            if METRICS_AVAILABLE:
                dlq_write_errors_total.labels(topic=self.config.topic, error_type="unknown").inc()
            return False

    def _delivery_report(self, err, msg):
        """Delivery callback for Kafka producer."""
        if err is not None:
            logger.error(f"Message delivery failed: {err}")
            if METRICS_AVAILABLE:
                dlq_write_errors_total.labels(topic=self.config.topic, error_type="delivery").inc()
        else:
            logger.debug(f"Message delivered to {msg.topic()} [{msg.partition()}]")

    def flush(self, timeout: float = 10.0):
        """Wait for all outstanding messages to be delivered."""
        if self._producer:
            self._producer.flush(timeout)

    def close(self):
        """Close the producer."""
        if self._producer:
            self._producer.flush(5.0)
            # No explicit close in confluent_kafka Producer, just let it be garbage collected

# ------------------------------------------------------------------------------
# DLQ Consumer (for debugging / manual inspection)
# ------------------------------------------------------------------------------

class DLQConsumer:
    """
    Simple consumer for reading from the DLQ.
    Used for debugging and manual inspection, not for automated replay.
    The replay logic is in DLQReplayOrchestrator.
    """

    def __init__(self, config: DeadLetterConfig, group_id: str = "dlq-debug"):
        self.config = config
        self._consumer = None
        self.group_id = group_id
        self._init_consumer()

    def _init_consumer(self):
        if not CONFLUENT_KAFKA_AVAILABLE:
            logger.warning("confluent_kafka not available, DLQ consumer simulated")
            return

        consumer_conf = {
            'bootstrap.servers': self.config.bootstrap_servers,
            'group.id': self.group_id,
            'auto.offset.reset': 'earliest',
            'enable.auto.commit': False,
            'max.poll.interval.ms': 300000,
        }
        if self.config.consumer_config:
            consumer_conf.update(self.config.consumer_config)
        self._consumer = Consumer(consumer_conf)
        self._consumer.subscribe([self.config.topic])

    def poll(self, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
        """
        Poll for a single message.
        Returns deserialized message dict, or None if no message.
        """
        if not self._consumer:
            return None
        msg = self._consumer.poll(timeout)
        if msg is None:
            return None
        if msg.error():
            if msg.error().code() == KafkaError._PARTITION_EOF:
                # End of partition, not an error
                return None
            else:
                raise KafkaException(msg.error())
        # Deserialize
        try:
            value = json.loads(msg.value().decode('utf-8'))
        except Exception as e:
            logger.error(f"Failed to deserialize message: {e}")
            value = {"error": "deserialization_failed", "raw": str(msg.value())}
        # Add metadata
        result = {
            "value": value,
            "key": msg.key().decode('utf-8') if msg.key() else None,
            "topic": msg.topic(),
            "partition": msg.partition(),
            "offset": msg.offset(),
            "timestamp": msg.timestamp()[1] if msg.timestamp()[0] != 0 else None,
            "headers": dict(msg.headers()) if msg.headers() else {},
        }
        return result

    def commit(self):
        """Commit offsets."""
        if self._consumer:
            self._consumer.commit(asynchronous=False)

    def close(self):
        if self._consumer:
            self._consumer.close()

# ------------------------------------------------------------------------------
# Convenience function to create a DLQ instance from env vars
# ------------------------------------------------------------------------------

def default_dlq() -> DeadLetterQueue:
    """
    Create a DeadLetterQueue with default configuration from environment.
    """
    import os
    config = DeadLetterConfig(
        topic=os.environ.get("DLQ_TOPIC", "fraud_ring_dlq"),
        bootstrap_servers=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        max_retries=int(os.environ.get("DLQ_MAX_RETRIES", "3")),
        retry_backoff_ms=int(os.environ.get("DLQ_RETRY_BACKOFF_MS", "100")),
    )
    return DeadLetterQueue(config)

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------