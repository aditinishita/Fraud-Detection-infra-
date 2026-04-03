# inference/adaptive_batch_controller.py
# v7 — Adaptive Triton batch controller that adjusts max_batch_delay based on real‑time TPS

import asyncio
import time
import logging
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.inference.triton_client import TritonClient
from fraud_ring.inference.load_shedder import LoadShedder, DegradationMode
from fraud_ring.sre.metrics import triton_batch_delay_ms, triton_max_batch_size_setting
from fraud_ring.sre.tracing import trace_span, get_tracer

logger = logging.getLogger(__name__)
tracer = get_tracer(__name__)

# ------------------------------------------------------------------------------
# Policy table: TPS ranges to (delay_ms, max_batch_size)
# ------------------------------------------------------------------------------

# As defined in v7 blueprint
BATCH_POLICY: Dict[Tuple[int, int], Tuple[int, int]] = {
    # (tps_lower, tps_upper): (delay_ms, max_batch_size)
    (0, 500):      (1, 8),
    (500, 2000):   (2, 16),
    (2000, 5000):  (3, 32),
    (5000, 8000):  (5, 48),
    (8000, 99999): (8, 64),   # Upper bound large; load shedder handles beyond 20k
}

# ------------------------------------------------------------------------------
# Data classes
# ------------------------------------------------------------------------------

@dataclass
class BatchPolicy:
    """Current batch policy."""
    delay_ms: int
    max_batch_size: int
    tps_lower: int
    tps_upper: int

    def __eq__(self, other):
        return (self.delay_ms == other.delay_ms and
                self.max_batch_size == other.max_batch_size)

# ------------------------------------------------------------------------------
# TritonAdaptiveBatchController
# ------------------------------------------------------------------------------

class TritonAdaptiveBatchController:
    """
    Dynamically adjusts Triton's dynamic batching parameters based on current TPS.

    The controller runs a background loop that reads TPS from LoadShedder,
    selects the appropriate policy from the table, and updates Triton's model
    configuration via TritonClient.update_batch_config().

    It also records latency statistics per policy to enable future tuning.
    """

    def __init__(
        self,
        triton_client: TritonClient,
        load_shedder: LoadShedder,
        update_interval_seconds: int = 10,
        policy_table: Optional[Dict[Tuple[int, int], Tuple[int, int]]] = None,
    ):
        self.triton = triton_client
        self.load_shedder = load_shedder
        self.update_interval = update_interval_seconds
        self.policy_table = policy_table or BATCH_POLICY

        self.current_policy: Optional[BatchPolicy] = None
        self._running = False
        self._task: Optional[asyncio.Task] = None

        # Latency tracking per policy
        self._policy_latencies: Dict[Tuple[int, int], list] = {}  # key = (delay_ms, max_batch_size)

    async def start(self):
        """Start the background update loop."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._update_loop())
        logger.info("TritonAdaptiveBatchController started")

    async def stop(self):
        """Stop the background loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("TritonAdaptiveBatchController stopped")

    async def _update_loop(self):
        """Periodically evaluate TPS and update Triton config."""
        while self._running:
            try:
                # Get current TPS from load shedder
                tps = self.load_shedder.current_tps()

                # Select policy
                policy = self._select_policy(tps)

                # Update if changed
                if self.current_policy != policy:
                    success = await self.triton.update_batch_config(policy.delay_ms, policy.max_batch_size)
                    if success:
                        self.current_policy = policy
                        # Update metrics
                        triton_batch_delay_ms.set(policy.delay_ms)
                        triton_max_batch_size_setting.set(policy.max_batch_size)
                        logger.info(
                            f"Updated batch config: delay={policy.delay_ms}ms, "
                            f"max_batch={policy.max_batch_size} (TPS={tps:.1f})"
                        )
                    else:
                        logger.error("Failed to update Triton batch config")

                await asyncio.sleep(self.update_interval)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in adaptive batch controller: {e}")
                await asyncio.sleep(5)  # backoff on error

    def _select_policy(self, tps: float) -> BatchPolicy:
        """
        Select the appropriate policy based on TPS.
        """
        for (lower, upper), (delay, max_batch) in self.policy_table.items():
            if lower <= tps < upper:
                return BatchPolicy(delay, max_batch, lower, upper)

        # Fallback: highest TPS range (should have been covered)
        # If tps >= last upper bound, use the last policy
        last_key = max(self.policy_table.keys(), key=lambda k: k[1])
        delay, max_batch = self.policy_table[last_key]
        return BatchPolicy(delay, max_batch, last_key[0], last_key[1])

    def record_latency(self, policy: BatchPolicy, latency_ms: float):
        """
        Record observed inference latency for a given policy.
        This can be used for offline analysis or future policy tuning.
        """
        key = (policy.delay_ms, policy.max_batch_size)
        if key not in self._policy_latencies:
            self._policy_latencies[key] = []
        self._policy_latencies[key].append(latency_ms)
        # Keep bounded list (last 1000)
        if len(self._policy_latencies[key]) > 1000:
            self._policy_latencies[key] = self._policy_latencies[key][-1000:]

    def get_policy_performance_report(self) -> Dict[str, Any]:
        """
        Return statistics for each policy (p50, p99, count).
        """
        report = {}
        for (delay, max_batch), latencies in self._policy_latencies.items():
            if not latencies:
                continue
            latencies_sorted = sorted(latencies)
            p50 = latencies_sorted[len(latencies_sorted)//2]
            p99 = latencies_sorted[int(0.99 * len(latencies_sorted))]
            report[f"delay_{delay}_maxbatch_{max_batch}"] = {
                "count": len(latencies),
                "p50_ms": p50,
                "p99_ms": p99,
            }
        return report

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------