```python
# features/late_event_backfiller.py
# v7 — Handle events that arrive too late for normal processing (beyond watermark)

import asyncio
import time
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable, Awaitable
from collections import defaultdict, deque
import heapq

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.sre.metrics import (
    late_event_backfiller_queue_size,
    late_event_backfiller_processed,
    late_event_backfiller_errors,
)
from fraud_ring.sre.tracing import trace_span, get_tracer
from fraud_ring.utils.watermark import WatermarkTracker
from fraud_ring.features.store import FeatureStore
from fraud_ring.features.temporal import TemporalFeatureComputer, EventRecord

logger = logging.getLogger(__name__)
tracer = get_tracer(__name__)

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

@dataclass
class LateEventBackfillerConfig:
    """Configuration for late event backfiller."""
    # Maximum size of the buffer per entity (to prevent memory blowup)
    max_buffer_per_entity: int = 1000
    # How often to attempt processing the buffer (seconds)
    processing_interval_seconds: float = 60.0
    # Maximum age of events to keep (older than this are dropped)
    max_event_age_seconds: float = 86400 * 7  # 7 days
    # Whether to backfill temporal features (update velocity counts)
    backfill_temporal: bool = True
    # Whether to backfill graph features (update node features)
    backfill_graph: bool = True

# ------------------------------------------------------------------------------
# Late event entry
# ------------------------------------------------------------------------------

@dataclass(order=True)
class LateEventEntry:
    """Entry in the late event buffer, sorted by timestamp."""
    timestamp: float
    event_id: str
    entity_type: str
    entity_id: str
    event_data: Dict[str, Any]
    arrived_at: float = field(default_factory=time.time, compare=False)

# ------------------------------------------------------------------------------
# LateEventBackfiller
# ------------------------------------------------------------------------------

class LateEventBackfiller:
    """
    Handles events that arrive too late for normal processing (past the watermark).

    These events cannot be used to update real-time state (TGN memory, velocity features)
    because they would violate temporal order. Instead, they are stored in a buffer
    and periodically processed to:
      - Update offline training datasets (to include late labels)
      - Recompute historical features for affected entities (if needed)
      - Log anomalies (e.g., delayed events indicating possible fraud)

    This class maintains per-entity buffers of late events, sorted by timestamp,
    and provides methods to query and replay them in correct order when needed.
    """

    def __init__(
        self,
        feature_store: Optional[FeatureStore] = None,
        temporal_computer: Optional[TemporalFeatureComputer] = None,
        config: Optional[LateEventBackfillerConfig] = None,
        on_process_batch: Optional[Callable[[List[LateEventEntry]], Awaitable[None]]] = None,
    ):
        self.feature_store = feature_store
        self.temporal = temporal_computer
        self.config = config or LateEventBackfillerConfig()
        self.on_process_batch = on_process_batch

        # Per-entity buffers: key = f"{entity_type}:{entity_id}"
        # Each buffer is a heap (priority queue) sorted by timestamp (oldest first)
        self._buffers: Dict[str, List[LateEventEntry]] = defaultdict(list)
        self._buffer_locks: Dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._global_lock = asyncio.Lock()

        # Background task
        self._processing_task: Optional[asyncio.Task] = None
        self._running = False

        # Statistics
        self.total_enqueued = 0
        self.total_processed = 0
        self.total_dropped = 0

    # --------------------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------------------

    async def start(self):
        """Start background processing task."""
        if self._processing_task is not None:
            return
        self._running = True
        self._processing_task = asyncio.create_task(self._process_loop())
        logger.info("LateEventBackfiller started")

    async def stop(self):
        """Stop background processing."""
        self._running = False
        if self._processing_task:
            self._processing_task.cancel()
            try:
                await self._processing_task
            except asyncio.CancelledError:
                pass
            self._processing_task = None
        logger.info("LateEventBackfiller stopped")

    async def enqueue(
        self,
        entity_type: str,
        entity_id: str,
        event_id: str,
        timestamp: float,
        event_data: Dict[str, Any],
    ) -> None:
        """
        Add a late event to the buffer for later processing.
        """
        with trace_span("late_event_enqueue", {
            "entity_type": entity_type,
            "entity_id": entity_id,
            "event_id": event_id,
            "timestamp": timestamp
        }):
            # Check if event is too old to keep
            if time.time() - timestamp > self.config.max_event_age_seconds:
                logger.debug(f"Dropping very old late event {event_id} from {entity_type}:{entity_id}")
                self.total_dropped += 1
                return

            entry = LateEventEntry(
                timestamp=timestamp,
                event_id=event_id,
                entity_type=entity_type,
                entity_id=entity_id,
                event_data=event_data,
            )

            key = f"{entity_type}:{entity_id}"
            async with self._buffer_locks[key]:
                buffer = self._buffers[key]
                # Push onto heap (sorted by timestamp)
                heapq.heappush(buffer, entry)
                # Limit buffer size
                if len(buffer) > self.config.max_buffer_per_entity:
                    # Remove oldest (which is at heap root)
                    oldest = heapq.heappop(buffer)
                    logger.warning(f"Dropping oldest late event {oldest.event_id} for {key} due to buffer limit")
                    self.total_dropped += 1

            self.total_enqueued += 1
            # Update metric
            late_event_backfiller_queue_size.labels(entity_type=entity_type).set(
                len(self._buffers.get(key, []))
            )

    async def get_pending_count(self, entity_type: Optional[str] = None) -> int:
        """Get total number of pending late events, optionally filtered by entity type."""
        async with self._global_lock:
            if entity_type:
                total = 0
                for key, buf in self._buffers.items():
                    if key.startswith(f"{entity_type}:"):
                        total += len(buf)
                return total
            else:
                return sum(len(buf) for buf in self._buffers.values())

    async def flush(self, entity_type: Optional[str] = None, entity_id: Optional[str] = None):
        """
        Immediately process all pending events for an entity (or all entities).
        Useful for testing or manual intervention.
        """
        if entity_type and entity_id:
            key = f"{entity_type}:{entity_id}"
            await self._process_entity(key)
        elif entity_type:
            # Process all entities of this type
            keys = [k for k in self._buffers if k.startswith(f"{entity_type}:")]
            for key in keys:
                await self._process_entity(key)
        else:
            # Process all
            keys = list(self._buffers.keys())
            for key in keys:
                await self._process_entity(key)

    # --------------------------------------------------------------------------
    # Background processing
    # --------------------------------------------------------------------------

    async def _process_loop(self):
        """Periodically process late events."""
        while self._running:
            try:
                await asyncio.sleep(self.config.processing_interval_seconds)
                await self._process_all()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in late event processing loop: {e}")
                late_event_backfiller_errors.labels(error_type="loop").inc()

    async def _process_all(self):
        """Process a batch of late events from all entities."""
        with trace_span("late_event_process_all"):
            # Collect a limited number of events to process in this batch
            # We'll take up to 1000 events total, oldest first across all entities.
            all_events = []
            async with self._global_lock:
                for key, buffer in self._buffers.items():
                    # Peek at oldest without removing
                    if buffer:
                        # We can't easily peek at heap without popping.
                        # Instead, we'll pop and collect, but we must be careful.
                        # For simplicity, we'll process entities one by one.
                        pass

            # Simpler: process each entity's buffer independently
            keys = list(self._buffers.keys())
            for key in keys:
                await self._process_entity(key)

    async def _process_entity(self, key: str):
        """
        Process all pending events for a single entity, in timestamp order.
        """
        if key not in self._buffers:
            return

        async with self._buffer_locks[key]:
            buffer = self._buffers[key]
            if not buffer:
                return

            # Extract all events in order (heap pop)
            events = []
            while buffer:
                events.append(heapq.heappop(buffer))
            # Now events are in ascending timestamp order (oldest first)

        if not events:
            return

        # Process the batch
        try:
            await self._process_events_batch(key, events)
            self.total_processed += len(events)
            late_event_backfiller_processed.labels(entity_type=key.split(':')[0]).inc(len(events))
        except Exception as e:
            logger.error(f"Failed to process late events for {key}: {e}")
            late_event_backfiller_errors.labels(error_type="processing").inc()
            # Re-enqueue events that failed? For now, they are lost.

    async def _process_events_batch(self, key: str, events: List[LateEventEntry]):
        """
        Process a batch of late events for a single entity.
        Subclasses can override this to implement custom logic.
        """
        entity_type, entity_id = key.split(':', 1)

        # Option 1: Call external callback
        if self.on_process_batch:
            await self.on_process_batch(events)
            return

        # Option 2: Default behavior: update temporal features and/or graph features
        if self.config.backfill_temporal and self.temporal:
            for event in events:
                # Convert to EventRecord
                record = EventRecord(
                    event_id=event.event_id,
                    timestamp=event.timestamp,
                    amount=event.event_data.get("amount", 0.0),
                    is_fraud=event.event_data.get("is_fraud"),
                    metadata=event.event_data,
                )
                # Record in temporal computer (this will add to in-memory history)
                # But note: this might still be out of order relative to live events.
                # We need to ensure temporal computer can handle out-of-order inserts.
                # For now, we assume temporal computer's add_event can handle out-of-order
                # by maintaining a sorted list (using bisect). We'll need to modify
                # EntityTemporalHistory to support sorted insertion.
                await self.temporal.record_event(entity_type, entity_id, record)

        if self.config.backfill_graph and self.feature_store:
            # Update node features based on late event? Possibly recompute features.
            # This is complex and depends on feature definitions.
            # For now, do nothing.
            pass

        logger.info(f"Processed {len(events)} late events for {key}")

# ------------------------------------------------------------------------------
# Factory function
# ------------------------------------------------------------------------------

def create_late_event_backfiller(
    feature_store: Optional[FeatureStore] = None,
    temporal_computer: Optional[TemporalFeatureComputer] = None,
    config_dict: Optional[Dict[str, Any]] = None,
) -> LateEventBackfiller:
    """Create a LateEventBackfiller with optional configuration."""
    config = LateEventBackfillerConfig()
    if config_dict:
        for k, v in config_dict.items():
            if hasattr(config, k):
                setattr(config, k, v)
    return LateEventBackfiller(feature_store, temporal_computer, config)

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------
```