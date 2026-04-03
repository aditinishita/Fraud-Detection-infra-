# features/temporal.py
# v7 — Temporal feature computation (velocity, windows, point‑in‑time aggregations)

import time
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Callable
import asyncio
import logging

import numpy as np

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.sre.tracing import trace_span, get_tracer
from fraud_ring.features.store import FeatureStore

logger = logging.getLogger(__name__)
tracer = get_tracer(__name__)

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

@dataclass
class TemporalConfig:
    """Configuration for temporal feature computation."""
    # Windows for velocity features (in seconds)
    velocity_windows: List[int] = field(default_factory=lambda: [3600, 86400, 604800])  # 1h, 24h, 7d
    # Maximum history length to keep per entity (for memory)
    max_history_per_entity: int = 1000
    # Whether to use point-in-time correct windows (training vs inference)
    point_in_time: bool = True

# ------------------------------------------------------------------------------
# Event record for temporal history
# ------------------------------------------------------------------------------

@dataclass
class EventRecord:
    """Record of a single event (e.g., transaction) for temporal aggregation."""
    event_id: str
    timestamp: float
    amount: float
    is_fraud: Optional[bool] = None  # only known for training data
    metadata: Dict[str, Any] = field(default_factory=dict)

# ------------------------------------------------------------------------------
# Temporal aggregator for a single entity (user, device, etc.)
# ------------------------------------------------------------------------------

class EntityTemporalHistory:
    """
    Maintains a time-ordered history of events for a single entity,
    supporting point-in-time queries for velocity features.
    """

    def __init__(self, entity_type: str, entity_id: str, max_size: int = 1000):
        self.entity_type = entity_type
        self.entity_id = entity_id
        self.max_size = max_size
        # Events stored as deque (oldest first) to efficiently pop from left
        self.events: deque = deque(maxlen=max_size)
        # Precomputed aggregates for common windows? Could be computed on the fly.
        # We'll just store events and compute on demand.

    def add_event(self, event: EventRecord):
        """Add a new event to history, maintaining chronological order."""
        # Events should be added in timestamp order; if not, we need to insert sorted.
        # For simplicity, assume they are added in order. If out of order, we could
        # use bisect, but deque doesn't support that. We'll trust the caller.
        self.events.append(event)

    def get_velocity_features(
        self,
        as_of: float,
        windows: List[int],
        amount_field: str = "amount"
    ) -> Dict[str, float]:
        """
        Compute velocity features as of a given timestamp.

        Returns a dict mapping:
          - f"count_{window}s" -> number of events in last window seconds
          - f"sum_amount_{window}s" -> sum of amounts in last window seconds
          - f"avg_amount_{window}s" -> average amount (or 0 if no events)
        """
        result = {}
        for window in windows:
            cutoff = as_of - window
            # Count events with timestamp >= cutoff
            # Since events are in order, we can iterate from the end.
            count = 0
            total = 0.0
            # Iterate backwards from most recent
            for event in reversed(self.events):
                if event.timestamp < cutoff:
                    break
                if event.timestamp <= as_of:  # only include events up to as_of
                    count += 1
                    total += event.amount
            result[f"count_{window}s"] = count
            result[f"sum_amount_{window}s"] = total
            result[f"avg_amount_{window}s"] = total / count if count > 0 else 0.0
        return result

    def get_fraud_rate_features(
        self,
        as_of: float,
        windows: List[int]
    ) -> Dict[str, float]:
        """
        Compute fraud rates for labeled events (training only).
        Returns for each window: f"fraud_rate_{window}s"
        """
        result = {}
        for window in windows:
            cutoff = as_of - window
            count = 0
            fraud_count = 0
            for event in reversed(self.events):
                if event.timestamp < cutoff:
                    break
                if event.timestamp <= as_of and event.is_fraud is not None:
                    count += 1
                    if event.is_fraud:
                        fraud_count += 1
            result[f"fraud_rate_{window}s"] = fraud_count / count if count > 0 else 0.0
        return result

# ------------------------------------------------------------------------------
# TemporalFeatureComputer: orchestrates temporal features across entities
# ------------------------------------------------------------------------------

class TemporalFeatureComputer:
    """
    Computes temporal features (velocity, fraud rates) for entities based on event history.

    For inference, maintains in-memory sliding windows per entity (bounded).
    For training, can load historical data from storage and compute point-in-time features.

    This class is designed to be used by the main FeatureComputer.
    """

    def __init__(
        self,
        config: Optional[TemporalConfig] = None,
        feature_store: Optional[FeatureStore] = None,
    ):
        self.config = config or TemporalConfig()
        self.feature_store = feature_store  # may be None in training

        # In-memory histories for live inference (key: f"{entity_type}:{entity_id}")
        self._histories: Dict[str, EntityTemporalHistory] = {}
        self._history_lock = asyncio.Lock()

    # --------------------------------------------------------------------------
    # Live ingestion (for inference)
    # --------------------------------------------------------------------------

    async def record_event(
        self,
        entity_type: str,
        entity_id: str,
        event: EventRecord,
    ):
        """Record an event for an entity in live memory."""
        key = f"{entity_type}:{entity_id}"
        async with self._history_lock:
            if key not in self._histories:
                self._histories[key] = EntityTemporalHistory(
                    entity_type, entity_id, self.config.max_history_per_entity
                )
            self._histories[key].add_event(event)

    async def get_velocity(
        self,
        entity_type: str,
        entity_id: str,
        as_of: float,
        windows: Optional[List[int]] = None,
    ) -> Dict[str, float]:
        """
        Get velocity features for an entity as of a given timestamp.
        If no history in memory, returns zeros.
        """
        windows = windows or self.config.velocity_windows
        key = f"{entity_type}:{entity_id}"
        async with self._history_lock:
            history = self._histories.get(key)
            if history is None:
                # Return zeros
                result = {}
                for w in windows:
                    result[f"count_{w}s"] = 0
                    result[f"sum_amount_{w}s"] = 0.0
                    result[f"avg_amount_{w}s"] = 0.0
                return result
            return history.get_velocity_features(as_of, windows)

    async def get_fraud_rate(
        self,
        entity_type: str,
        entity_id: str,
        as_of: float,
        windows: Optional[List[int]] = None,
    ) -> Dict[str, float]:
        """
        Get fraud rate features (only meaningful if labels are stored, typically in training).
        For inference, may return zeros or rely on precomputed rates from feature store.
        """
        # In inference, we might not have labels. This should be handled by the main computer.
        return {}

    # --------------------------------------------------------------------------
    # Point-in-time queries for training (using feature store)
    # --------------------------------------------------------------------------

    async def compute_velocity_from_store(
        self,
        entity_type: str,
        entity_id: str,
        as_of: float,
        windows: List[int],
        feature_store: FeatureStore,
    ) -> Dict[str, float]:
        """
        Compute velocity features by querying historical events from feature store.
        Used in training where we don't have in-memory history.
        """
        # In a real system, the feature store would maintain historical event logs.
        # For simplicity, we assume we can retrieve a list of past events for the entity.
        # This is a placeholder; actual implementation would depend on storage.
        # We might store events in a time-series DB or in the graph as edges.
        # For now, return zeros.
        logger.warning("compute_velocity_from_store not fully implemented")
        result = {}
        for w in windows:
            result[f"count_{w}s"] = 0
            result[f"sum_amount_{w}s"] = 0.0
            result[f"avg_amount_{w}s"] = 0.0
        return result

    # --------------------------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------------------------

    async def clear_history(self, entity_type: Optional[str] = None, entity_id: Optional[str] = None):
        """Clear in-memory history for testing or memory management."""
        async with self._history_lock:
            if entity_type and entity_id:
                key = f"{entity_type}:{entity_id}"
                self._histories.pop(key, None)
            else:
                self._histories.clear()

# ------------------------------------------------------------------------------
# Utility functions for time-based feature engineering
# ------------------------------------------------------------------------------

def cyclical_time_features(timestamp: float) -> Tuple[float, float]:
    """
    Convert timestamp to cyclical features (sin/cos of hour, day, etc.)
    Returns (hour_sin, hour_cos) for the hour of day.
    """
    dt = datetime.fromtimestamp(timestamp)
    hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
    hour_sin = math.sin(2 * math.pi * hour / 24.0)
    hour_cos = math.cos(2 * math.pi * hour / 24.0)
    return hour_sin, hour_cos

def days_since(timestamp: float, reference: float) -> float:
    """Compute days between two timestamps (floating point)."""
    return (timestamp - reference) / 86400.0

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------