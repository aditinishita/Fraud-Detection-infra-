# inference/latency_budget.py
# v7 — Latency budget definitions and enforcement for each degradation mode

import time
from enum import Enum
from typing import Optional, Dict, Any

# ------------------------------------------------------------------------------
# Metrics integration (optional)
# ------------------------------------------------------------------------------

try:
    from fraud_ring.sre.metrics import latency_budget_exceeded
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False
    def latency_budget_exceeded(*args, **kwargs): pass

# ------------------------------------------------------------------------------
# Mode enumeration (replicated from load_shedder to avoid circular imports)
# ------------------------------------------------------------------------------

class DegradationMode(Enum):
    """Serving mode determined by load shedder."""
    FULL = "FULL"          # 2-hop subgraph, all features
    DEGRADED = "DEGRADED"  # 1-hop subgraph, all node types
    MINIMAL = "MINIMAL"    # user + transaction only
    FALLBACK = "FALLBACK"  # rule‑based fallback (no model)

# ------------------------------------------------------------------------------
# Latency budget configuration (in milliseconds)
# ------------------------------------------------------------------------------

# Target p99 latency budgets per mode (from v7 blueprint)
# These are the end‑to‑end latency targets for the entire scoring request.
MODE_LATENCY_BUDGET_MS: Dict[DegradationMode, float] = {
    DegradationMode.FULL: 100.0,
    DegradationMode.DEGRADED: 60.0,
    DegradationMode.MINIMAL: 30.0,
    DegradationMode.FALLBACK: 10.0,
}

# Breakdown budgets for internal components (optional)
# These are used by the GraphWriteCoordinator and Scorer to self‑regulate.
COMPONENT_BUDGETS_MS: Dict[str, float] = {
    "subgraph_fetch": 50.0,      # max time to fetch subgraph (all modes)
    "feature_assembly": 10.0,    # assemble features
    "model_inference": 30.0,      # Triton inference (for FULL)
    "explainability": 5.0,        # explanation generation
    "cache_checks": 2.0,          # cache lookups
}

# ------------------------------------------------------------------------------
# LatencyBudget class
# ------------------------------------------------------------------------------

class LatencyBudget:
    """
    Tracks and enforces latency budgets for scoring requests.

    Usage:
        budget = LatencyBudget(mode=DegradationMode.FULL)
        # ... do work, call budget.checkpoint() after each step
        if budget.exceeded():
            # trigger fallback or log
    """

    def __init__(
        self,
        mode: DegradationMode,
        start_time: Optional[float] = None,
        track_components: bool = True,
    ):
        self.mode = mode
        self.total_budget_ms = MODE_LATENCY_BUDGET_MS.get(mode, 100.0)
        self.start_time = start_time or time.perf_counter()
        self.track_components = track_components
        self.component_times: Dict[str, float] = {}
        self.last_checkpoint = self.start_time
        self.exceeded_flag = False

    def checkpoint(self, component_name: str) -> float:
        """
        Record time spent since last checkpoint under component_name.
        Returns elapsed milliseconds since last checkpoint.
        """
        now = time.perf_counter()
        elapsed_ms = (now - self.last_checkpoint) * 1000.0
        if self.track_components:
            self.component_times[component_name] = elapsed_ms
        self.last_checkpoint = now

        # Check if total budget exceeded
        total_elapsed = (now - self.start_time) * 1000.0
        if total_elapsed > self.total_budget_ms and not self.exceeded_flag:
            self.exceeded_flag = True
            if METRICS_AVAILABLE:
                latency_budget_exceeded.labels(mode=self.mode.value).inc()

        return elapsed_ms

    def remaining_ms(self) -> float:
        """Return remaining budget in milliseconds."""
        elapsed = (time.perf_counter() - self.start_time) * 1000.0
        return max(0.0, self.total_budget_ms - elapsed)

    def exceeded(self) -> bool:
        """Return True if total budget has been exceeded."""
        if not self.exceeded_flag:
            elapsed = (time.perf_counter() - self.start_time) * 1000.0
            if elapsed > self.total_budget_ms:
                self.exceeded_flag = True
        return self.exceeded_flag

    def get_stats(self) -> Dict[str, Any]:
        """Return diagnostic information."""
        return {
            "mode": self.mode.value,
            "total_budget_ms": self.total_budget_ms,
            "elapsed_ms": (time.perf_counter() - self.start_time) * 1000.0,
            "remaining_ms": self.remaining_ms(),
            "exceeded": self.exceeded_flag,
            "component_times": self.component_times.copy(),
        }

# ------------------------------------------------------------------------------
# Convenience function to get budget for a mode
# ------------------------------------------------------------------------------

def get_budget_for_mode(mode: DegradationMode) -> float:
    """Return the total latency budget for a given mode (in ms)."""
    return MODE_LATENCY_BUDGET_MS.get(mode, 100.0)

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------