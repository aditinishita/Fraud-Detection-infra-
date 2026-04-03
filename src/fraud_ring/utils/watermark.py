# utils/watermark.py
# v7 — Watermark tracking for event-time processing and out-of-order detection

import time
import threading
from dataclasses import dataclass
from typing import Optional, Callable, List
from datetime import datetime, timedelta

# ------------------------------------------------------------------------------
# Watermark configuration
# ------------------------------------------------------------------------------

@dataclass
class WatermarkConfig:
    """
    Configuration for watermark tracking.

    Attributes:
        allowed_lateness_seconds: Maximum allowed lateness (event_time - watermark)
                                  before an event is considered "too late".
        idle_timeout_seconds: If no events received for this long, advance watermark
                              to current time minus allowed_lateness (prevents watermark
                              from stalling during idle periods).
        emit_interval_seconds: How often to emit watermark updates to listeners.
    """
    allowed_lateness_seconds: float = 60.0      # 1 minute default
    idle_timeout_seconds: float = 10.0           # advance after 10s idle
    emit_interval_seconds: float = 1.0           # emit every second

# ------------------------------------------------------------------------------
# Watermark tracker
# ------------------------------------------------------------------------------

class WatermarkTracker:
    """
    Tracks the current watermark based on observed event timestamps.

    The watermark is defined as the maximum event timestamp seen so far,
    minus the allowed lateness. Events with timestamps below the watermark
    are considered "late" and may be discarded or sent to a backfill path.

    This class is thread-safe.
    """

    def __init__(
        self,
        config: WatermarkConfig,
        listener: Optional[Callable[[float], None]] = None
    ):
        """
        Args:
            config: WatermarkConfig instance.
            listener: Optional callback invoked when watermark advances.
                      The callback receives the new watermark (timestamp).
        """
        self.config = config
        self.listener = listener
        self._lock = threading.RLock()
        self._max_timestamp: Optional[float] = None   # max event time seen
        self._last_event_time: Optional[float] = None # monotonic time of last event (for idle detection)
        self._watermark: Optional[float] = None       # current watermark
        self._last_emit_time: float = 0.0              # last time listener was called

    def update(self, event_time: float) -> None:
        """
        Update the tracker with a new event timestamp.

        Args:
            event_time: Event time in seconds (Unix timestamp).
        """
        with self._lock:
            now = time.time()
            self._last_event_time = now

            if self._max_timestamp is None or event_time > self._max_timestamp:
                self._max_timestamp = event_time
                # Recompute watermark
                new_watermark = self._max_timestamp - self.config.allowed_lateness_seconds
                self._watermark = new_watermark

                # Emit if enough time passed
                if now - self._last_emit_time >= self.config.emit_interval_seconds:
                    self._emit()
            else:
                # No change to max, watermark unchanged
                pass

    def watermark(self) -> Optional[float]:
        """
        Return the current watermark (may be None if no events seen).
        """
        with self._lock:
            # If idle, advance watermark to current time minus allowed lateness
            if self._max_timestamp is not None and self._last_event_time is not None:
                idle_duration = time.time() - self._last_event_time
                if idle_duration > self.config.idle_timeout_seconds:
                    # Advance watermark as if we had seen a dummy event at now
                    # but do not update max_timestamp; just compute watermark based on current time
                    # This prevents watermark from stalling during quiet periods.
                    # Note: watermark cannot exceed max_timestamp - allowed_lateness,
                    # so we take the max of computed and actual.
                    time_based = time.time() - self.config.allowed_lateness_seconds
                    if time_based > self._watermark:
                        # Only advance if time_based is higher
                        self._watermark = time_based
                        # No need to emit here; we'll emit on next call or idle check can emit
            return self._watermark

    def is_late(self, event_time: float) -> bool:
        """
        Determine if an event with the given timestamp is late relative to current watermark.

        Args:
            event_time: Event timestamp.

        Returns:
            True if event_time is less than current watermark, False otherwise.
            If watermark not yet established, returns False.
        """
        w = self.watermark()
        if w is None:
            return False
        return event_time < w

    def reset(self) -> None:
        """
        Reset tracker to initial state (e.g., for partition reassignment).
        """
        with self._lock:
            self._max_timestamp = None
            self._last_event_time = None
            self._watermark = None
            self._last_emit_time = 0.0

    def _emit(self) -> None:
        """Call listener if watermark changed and emit interval elapsed."""
        if self.listener is None or self._watermark is None:
            return
        now = time.time()
        if now - self._last_emit_time >= self.config.emit_interval_seconds:
            self.listener(self._watermark)
            self._last_emit_time = now

    def get_stats(self) -> dict:
        """Return diagnostic stats."""
        with self._lock:
            return {
                "max_timestamp": self._max_timestamp,
                "watermark": self._watermark,
                "last_event_time": self._last_event_time,
                "allowed_lateness": self.config.allowed_lateness_seconds,
            }

# ------------------------------------------------------------------------------
# Convenience function to check if an event is too late for processing
# ------------------------------------------------------------------------------

def is_too_late(
    event_time: float,
    watermark: Optional[float],
    allowed_lateness_seconds: float
) -> bool:
    """
    Stateless helper to decide if an event is too late given a watermark.
    """
    if watermark is None:
        return False
    # Event is too late if its time is less than watermark minus some slack?
    # Typically: late if event_time < watermark (since watermark = max - allowed_lateness)
    # This means event_time < max - allowed_lateness => late.
    return event_time < watermark

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------