# graph/conflict_resolver.py
# v7 — Vector clock based conflict resolution for graph writes (multi-region)

import time
import json
import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Any, Tuple, Union
from enum import Enum

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Tombstone marker
# ------------------------------------------------------------------------------

TOMBSTONE = "__TOMBSTONE__"
DELETED = "__DELETED__"

# ------------------------------------------------------------------------------
# Vector clock implementation
# ------------------------------------------------------------------------------

@dataclass
class VectorClock:
    """
    Vector clock for tracking causal history of a graph element (node or edge).

    Each entry is a (region_id, timestamp) pair.
    """
    entries: Dict[str, float] = field(default_factory=dict)

    def increment(self, region: str, timestamp: Optional[float] = None) -> 'VectorClock':
        """Increment the clock for a given region (set to current time if not provided)."""
        if timestamp is None:
            timestamp = time.time()
        self.entries[region] = timestamp
        return self

    def merge(self, other: 'VectorClock') -> 'VectorClock':
        """Merge another vector clock into this one (per-element max)."""
        for region, ts in other.entries.items():
            if region not in self.entries or ts > self.entries[region]:
                self.entries[region] = ts
        return self

    def compare(self, other: 'VectorClock') -> Optional[bool]:
        """
        Compare two vector clocks.
        Returns:
            True if this clock is causally after other (dominates).
            False if this clock is causally before other (is dominated).
            None if concurrent.
        """
        # Check if self >= other (every entry >= corresponding other entry)
        self_ge = all(
            self.entries.get(region, 0) >= ts
            for region, ts in other.entries.items()
        )
        # Check if other >= self
        other_ge = all(
            other.entries.get(region, 0) >= ts
            for region, ts in self.entries.items()
        )

        if self_ge and other_ge:
            # They are equal in the sense that all entries match exactly
            # We need to decide: if equal, we say they are causally equal (return True? False?).
            # Typically, if equal, we say not after nor before. We'll return None for concurrent.
            # But if all entries exactly equal, they are identical, so maybe we treat as equal.
            # For conflict resolution, equality means no conflict.
            if self.entries == other.entries:
                return None  # identical, treat as concurrent? Actually identical means no need to resolve.
            # If both ge but not equal, it's impossible (must be equal). So if both true and not equal, contradiction.
            # So we'll treat as concurrent.
            return None

        if self_ge:
            return True   # self dominates other
        if other_ge:
            return False  # other dominates self
        return None       # concurrent

    def to_json(self) -> str:
        return json.dumps(self.entries)

    @classmethod
    def from_json(cls, data: str) -> 'VectorClock':
        entries = json.loads(data)
        return cls(entries=entries)

    def __repr__(self):
        return f"VectorClock({self.entries})"

# ------------------------------------------------------------------------------
# Conflict resolution modes
# ------------------------------------------------------------------------------

class ResolutionStrategy(Enum):
    LAST_WRITE_WINS = "lww"           # Use latest timestamp globally
    VECTOR_CLOCK = "vector_clock"      # Use vector clock causality
    CUSTOM = "custom"                   # Custom function

# ------------------------------------------------------------------------------
# ConflictResolver: resolves conflicts for graph writes
# ------------------------------------------------------------------------------

class ConflictResolver:
    """
    Resolves conflicts between two versions of a graph element (node or edge).

    Supports:
      - Vector clock based causal resolution.
      - Last-write-wins (LWW) fallback.
      - Tombstone awareness (deleted elements).
    """

    def __init__(self, strategy: ResolutionStrategy = ResolutionStrategy.VECTOR_CLOCK):
        self.strategy = strategy

    def resolve_node(
        self,
        key: str,
        existing: Optional[Dict[str, Any]],
        incoming: Dict[str, Any],
        existing_clock: Optional[VectorClock],
        incoming_clock: VectorClock,
    ) -> Tuple[Dict[str, Any], VectorClock]:
        """
        Resolve conflict for a node.

        Args:
            key: Node identifier (for logging).
            existing: Existing node data (or None if new).
            incoming: New node data.
            existing_clock: Vector clock of existing data (or None if no existing).
            incoming_clock: Vector clock of incoming data.

        Returns:
            (resolved_data, resolved_clock)
        """
        if existing is None:
            # No existing data, incoming wins
            return incoming, incoming_clock

        # Check for tombstone: if existing is tombstone, incoming may be resurrecting
        if existing.get("__deleted", False):
            # Existing is tombstone. If incoming is also tombstone? Actually incoming is an update.
            # Incoming may be a resurrection. We'll treat as a new version that wins over tombstone.
            # But we need to respect causality: if incoming is older than tombstone, it should be ignored.
            if self._is_causally_after(incoming_clock, existing_clock):
                # Incoming is newer, resurrect.
                return incoming, incoming_clock
            else:
                # Incoming is older than tombstone, ignore.
                return existing, existing_clock

        # Both exist, need to resolve
        if self.strategy == ResolutionStrategy.VECTOR_CLOCK:
            # Use vector clock causality
            cmp = incoming_clock.compare(existing_clock)
            if cmp is True:
                # incoming dominates existing
                return incoming, incoming_clock
            elif cmp is False:
                # existing dominates incoming
                return existing, existing_clock
            else:
                # Concurrent updates -> use LWW as tie-breaker
                return self._lww_resolve(key, existing, incoming, existing_clock, incoming_clock)

        elif self.strategy == ResolutionStrategy.LAST_WRITE_WINS:
            return self._lww_resolve(key, existing, incoming, existing_clock, incoming_clock)

        else:
            raise ValueError(f"Unsupported resolution strategy: {self.strategy}")

    def resolve_edge(
        self,
        edge_key: Tuple[str, str, str],  # (src_type, edge_type, dst_type) + ids?
        existing: Optional[Dict[str, Any]],
        incoming: Dict[str, Any],
        existing_clock: Optional[VectorClock],
        incoming_clock: VectorClock,
    ) -> Tuple[Dict[str, Any], VectorClock]:
        """
        Resolve conflict for an edge. Similar to node but may have different semantics.
        For simplicity, we reuse node resolution logic.
        """
        return self.resolve_node(str(edge_key), existing, incoming, existing_clock, incoming_clock)

    def _lww_resolve(
        self,
        key: str,
        existing: Dict[str, Any],
        incoming: Dict[str, Any],
        existing_clock: VectorClock,
        incoming_clock: VectorClock
    ) -> Tuple[Dict[str, Any], VectorClock]:
        """Last-write-wins resolution: pick the one with latest max timestamp."""
        # Find latest timestamp across all entries in both clocks
        existing_max = max(existing_clock.entries.values()) if existing_clock.entries else 0
        incoming_max = max(incoming_clock.entries.values()) if incoming_clock.entries else 0

        if incoming_max > existing_max:
            logger.debug(f"LWW: incoming wins for {key} (ts={incoming_max} > {existing_max})")
            return incoming, incoming_clock
        elif existing_max > incoming_max:
            logger.debug(f"LWW: existing wins for {key} (ts={existing_max} > {incoming_max})")
            return existing, existing_clock
        else:
            # Ties: pick the one with more regions? Or arbitrary.
            # We'll pick the one with lexicographically larger clock representation as tie-breaker.
            if incoming_clock.to_json() > existing_clock.to_json():
                return incoming, incoming_clock
            else:
                return existing, existing_clock

    def _is_causally_after(self, clock_a: VectorClock, clock_b: VectorClock) -> bool:
        """Return True if clock_a dominates clock_b."""
        cmp = clock_a.compare(clock_b)
        return cmp is True

# ------------------------------------------------------------------------------
# Tombstone utilities
# ------------------------------------------------------------------------------

def create_tombstone(original_key: str, clock: VectorClock) -> Dict[str, Any]:
    """
    Create a tombstone for a deleted element.
    """
    return {
        "__deleted": True,
        "__original_key": original_key,
        "__tombstone_time": time.time(),
        "clock": clock.to_json(),
    }

def is_tombstone(data: Dict[str, Any]) -> bool:
    """Check if data represents a tombstone."""
    return data.get("__deleted", False)

# ------------------------------------------------------------------------------
# Convenience function for resolving conflicts in a multi-region setting
# ------------------------------------------------------------------------------

def resolve_with_default_strategy(
    key: str,
    existing: Optional[Dict[str, Any]],
    incoming: Dict[str, Any],
    existing_clock_str: Optional[str],
    incoming_clock_str: str,
) -> Tuple[Dict[str, Any], VectorClock]:
    """
    High-level function to resolve a conflict using vector clocks (with LWW fallback).
    Expects clock strings (JSON). Returns resolved data and merged clock.
    """
    resolver = ConflictResolver(strategy=ResolutionStrategy.VECTOR_CLOCK)

    existing_clock = VectorClock.from_json(existing_clock_str) if existing_clock_str else VectorClock()
    incoming_clock = VectorClock.from_json(incoming_clock_str)

    return resolver.resolve_node(key, existing, incoming, existing_clock, incoming_clock)

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------