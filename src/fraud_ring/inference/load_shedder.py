# inference/load_shedder.py
# v7 — Dynamic load shedding and mode selection based on real‑time TPS

import time
import asyncio
import logging
from enum import Enum
from typing import Optional, Dict, Any, Callable
from collections import deque

# ------------------------------------------------------------------------------
# Metrics integration
# ------------------------------------------------------------------------------

try:
    from fraud_ring.sre.metrics import (
        load_shedder_current_tps,
        load_shedder_mode,
        load_shedder_shed_requests,
    )
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False
    def load_shedder_current_tps(*args, **kwargs): pass
    def load_shedder_mode(*args, **kwargs): pass
    def load_shedder_shed_requests(*args, **kwargs): pass

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Mode enumeration
# ------------------------------------------------------------------------------

class DegradationMode(Enum):
    """Serving mode determined by load shedder."""
    FULL = "FULL"          # 2‑hop subgraph, all features
    DEGRADED = "DEGRADED"  # 1‑hop subgraph, all node types
    MINIMAL = "MINIMAL"    # user + transaction only
    FALLBACK = "FALLBACK"  # rule‑based fallback (no model)

# ------------------------------------------------------------------------------
# Load shedding configuration
# ------------------------------------------------------------------------------

class LoadShedderConfig:
    """Configuration for load shedder thresholds."""

    def __init__(
        self,
        # TPS thresholds for mode transitions
        full_mode_max_tps: float = 5000.0,
        degraded_mode_max_tps: float = 10000.0,
        minimal_mode_max_tps: float = 20000.0,
        fallback_mode_max_tps: float = 50000.0,   # beyond this, shed (reject)
        # Smoothing window for TPS calculation (seconds)
        tps_window_seconds: float = 5.0,
        # Whether to enable probabilistic shedding
        probabilistic_shedding: bool = True,
        # Probability of shedding when at limit (0.0 = never, 1.0 = always)
        shed_probability: float = 0.1,
    ):
        self.full_mode_max_tps = full_mode_max_tps
        self.degraded_mode_max_tps = degraded_mode_max_tps
        self.minimal_mode_max_tps = minimal_mode_max_tps
        self.fallback_mode_max_tps = fallback_mode_max_tps
        self.tps_window_seconds = tps_window_seconds
        self.probabilistic_shedding = probabilistic_shedding
        self.shed_probability = shed_probability

# ------------------------------------------------------------------------------
# LoadShedder: tracks TPS and selects serving mode
# ------------------------------------------------------------------------------

class LoadShedder:
    """
    Real‑time load shedder that monitors incoming request rate (TPS)
    and selects the appropriate degradation mode.

    It maintains a sliding window of request timestamps to compute
    a smoothed TPS value, then applies thresholds to determine the mode.
    Optionally, it can probabilistically shed requests when approaching limits.
    """

    def __init__(
        self,
        config: Optional[LoadShedderConfig] = None,
    ):
        self.config = config or LoadShedderConfig()

        # Sliding window of request timestamps (for TPS calculation)
        self._request_timestamps: deque = deque()
        self._window_lock = asyncio.Lock()

        # Current TPS (smoothed)
        self._current_tps: float = 0.0
        self._last_tps_update: float = time.time()

        # Callbacks for mode changes (optional)
        self._mode_change_callbacks: list[Callable[[DegradationMode], None]] = []

        # Start background TPS updater
        self._running = False
        self._update_task: Optional[asyncio.Task] = None

    async def start(self):
        """Start background TPS updater."""
        if self._running:
            return
        self._running = True
        self._update_task = asyncio.create_task(self._update_loop())
        logger.info("LoadShedder started")

    async def stop(self):
        """Stop background updater."""
        self._running = False
        if self._update_task:
            self._update_task.cancel()
            try:
                await self._update_task
            except asyncio.CancelledError:
                pass
            self._update_task = None
        logger.info("LoadShedder stopped")

    async def record_request(self) -> DegradationMode:
        """
        Record an incoming request and determine the mode it should run in.
        Returns the selected mode for this request.
        """
        now = time.time()
        async with self._window_lock:
            self._request_timestamps.append(now)
            # Trim window
            cutoff = now - self.config.tps_window_seconds
            while self._request_timestamps and self._request_timestamps[0] < cutoff:
                self._request_timestamps.popleft()

        # Get current mode (based on TPS)
        mode = self.get_mode()

        # Probabilistic shedding if in FALLBACK mode
        if mode == DegradationMode.FALLBACK and self.config.probabilistic_shedding:
            # We're at capacity; decide whether to shed this request
            import random
            if random.random() < self.config.shed_probability:
                if METRICS_AVAILABLE:
                    load_shedder_shed_requests.inc()
                # Raise a special exception that the API layer will catch
                raise LoadSheddingError("Request shed due to high load")

        # Update metrics
        if METRICS_AVAILABLE:
            load_shedder_mode.labels(mode=mode.value).inc()

        return mode

    def get_mode(self) -> DegradationMode:
        """Determine current mode based on TPS thresholds."""
        tps = self.current_tps()

        if tps <= self.config.full_mode_max_tps:
            return DegradationMode.FULL
        elif tps <= self.config.degraded_mode_max_tps:
            return DegradationMode.DEGRADED
        elif tps <= self.config.minimal_mode_max_tps:
            return DegradationMode.MINIMAL
        else:
            return DegradationMode.FALLBACK

    def current_tps(self) -> float:
        """Return the current smoothed TPS."""
        return self._current_tps

    async def _update_loop(self):
        """Background task to periodically recompute TPS."""
        while self._running:
            try:
                await self._update_tps()
                await asyncio.sleep(1.0)  # update every second
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in TPS update loop: {e}")

    async def _update_tps(self):
        """Recompute TPS based on the request timestamp window."""
        now = time.time()
        async with self._window_lock:
            # Trim again (in case window changed)
            cutoff = now - self.config.tps_window_seconds
            while self._request_timestamps and self._request_timestamps[0] < cutoff:
                self._request_timestamps.popleft()
            count = len(self._request_timestamps)
            # TPS = count / window length
            if count > 1:
                # Use actual time span of oldest request to now
                oldest = self._request_timestamps[0]
                span = max(now - oldest, 1.0)  # at least 1 second
                tps = count / span
            else:
                tps = 0.0

        # Smooth with exponential moving average? For now, just use raw.
        self._current_tps = tps

        if METRICS_AVAILABLE:
            load_shedder_current_tps.set(tps)

    def register_mode_change_callback(self, callback: Callable[[DegradationMode], None]):
        """Register a callback to be notified when the mode changes."""
        self._mode_change_callbacks.append(callback)

    async def _notify_mode_change(self, old_mode: DegradationMode, new_mode: DegradationMode):
        """Notify callbacks of mode change."""
        if old_mode == new_mode:
            return
        for cb in self._mode_change_callbacks:
            try:
                if asyncio.iscoroutinefunction(cb):
                    await cb(new_mode)
                else:
                    cb(new_mode)
            except Exception as e:
                logger.error(f"Mode change callback error: {e}")

# ------------------------------------------------------------------------------
# Custom exception for load shedding
# ------------------------------------------------------------------------------

class LoadSheddingError(Exception):
    """Raised when a request is shed due to high load."""
    pass

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------