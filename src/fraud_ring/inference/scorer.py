# inference/scorer.py
# v7 — Main scoring orchestrator: load shedding, subgraph fetch, feature assembly,
#       Triton inference, cold start, and fallback

import asyncio
import time
import logging
from typing import Dict, Any, Optional, Tuple, List
import numpy as np

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.inference.load_shedder import LoadShedder, DegradationMode, LoadSheddingError
from fraud_ring.inference.latency_budget import LatencyBudget
from fraud_ring.inference.triton_client import TritonClient
from fraud_ring.inference.cold_start import ColdStartHandler
from fraud_ring.graph.write_coordinator import GraphWriteCoordinator
from fraud_ring.features.computers import FeatureComputer
from fraud_ring.utils.fallback import FallbackHandler, FallbackStrategy, fallback
from fraud_ring.sre.metrics import (
    http_requests_total,
    http_request_duration_seconds,
    scoring_latency,
    scoring_mode_distribution,
    scoring_cache_hit,
    scoring_fallback_triggered,
)
from fraud_ring.sre.tracing import trace_span, get_tracer

logger = logging.getLogger(__name__)
tracer = get_tracer(__name__)

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

class ScorerConfig:
    """Configuration for the scorer."""
    def __init__(
        self,
        cache_ttl_seconds: int = 300,          # 5 minutes
        max_cache_size: int = 100000,
        enable_cold_start: bool = True,
        cold_start_k: int = 5,
        fallback_score: float = 0.5,            # default score when fallback is used
    ):
        self.cache_ttl_seconds = cache_ttl_seconds
        self.max_cache_size = max_cache_size
        self.enable_cold_start = enable_cold_start
        self.cold_start_k = cold_start_k
        self.fallback_score = fallback_score

# ------------------------------------------------------------------------------
# Score cache entry
# ------------------------------------------------------------------------------

class ScoreCacheEntry:
    def __init__(self, score: float, timestamp: float, expiry: float):
        self.score = score
        self.timestamp = timestamp
        self.expiry = expiry

# ------------------------------------------------------------------------------
# Scorer
# ------------------------------------------------------------------------------

class Scorer:
    """
    Orchestrates the entire scoring flow for a transaction.

    Steps:
      1. Load shedding: determine mode (FULL/DEGRADED/MINIMAL/FALLBACK) based on TPS.
      2. Cache check: if score for this transaction exists and is fresh, return it.
      3. Subgraph fetch: get graph neighborhood around transaction according to mode.
      4. Feature assembly: combine node features into model input format.
      5. Model inference: call Triton (or fallback) to get score.
      6. Cold start: if transaction is new, generate embedding and update FAISS.
      7. Cache result and return.
    """

    def __init__(
        self,
        load_shedder: LoadShedder,
        graph_coordinator: GraphWriteCoordinator,
        feature_computer: FeatureComputer,
        triton_client: TritonClient,
        cold_start_handler: Optional[ColdStartHandler] = None,
        config: Optional[ScorerConfig] = None,
    ):
        self.load_shedder = load_shedder
        self.graph = graph_coordinator
        self.feature_computer = feature_computer
        self.triton = triton_client
        self.cold_start = cold_start_handler
        self.config = config or ScorerConfig()

        # Score cache
        self._score_cache: Dict[str, ScoreCacheEntry] = {}
        self._cache_lock = asyncio.Lock()

        # Fallback handler for scoring
        self.fallback_handler = FallbackHandler(
            name="scorer",
            config=FallbackConfig(
                strategy=FallbackStrategy.RETURN_NONE,
                default_value=self.config.fallback_score,
                log_failures=True,
            )
        )

    # --------------------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------------------

    @trace_span("score_transaction")
    async def score_transaction(
        self,
        transaction_id: str,
        user_id: str,
        device_id: str,
        ip_address: str,
        merchant_id: str,
        amount: float,
        timestamp: float,
        currency: str = "USD",
        payment_method: str = "credit_card",
        # Additional context for cold start
        extra_features: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Score a single transaction.

        Returns a dict containing:
            - score: float (0-1 fraud probability)
            - mode: str (FULL/DEGRADED/MINIMAL/FALLBACK)
            - latency_ms: total latency in milliseconds
            - from_cache: bool
            - cold_start_used: bool
            - explanation: dict (optional, if explainability enabled)
        """
        start_time = time.perf_counter()

        # Step 1: Load shedding – determine mode
        try:
            mode = await self.load_shedder.record_request()
        except LoadSheddingError:
            # Request is being shed – return fallback score quickly
            latency = (time.perf_counter() - start_time) * 1000
            return {
                "score": self.config.fallback_score,
                "mode": "FALLBACK",
                "latency_ms": latency,
                "from_cache": False,
                "cold_start_used": False,
                "explanation": {"reason": "shedded"},
            }

        # Step 2: Check cache
        cache_key = f"{transaction_id}:{mode.value}"
        cached = await self._get_cached_score(cache_key)
        if cached is not None:
            latency = (time.perf_counter() - start_time) * 1000
            if scoring_cache_hit is not None:
                scoring_cache_hit.labels(mode=mode.value).inc()
            return {
                "score": cached,
                "mode": mode.value,
                "latency_ms": latency,
                "from_cache": True,
                "cold_start_used": False,
            }

        # Step 3: Create latency budget for this request
        budget = LatencyBudget(mode)

        # Step 4: Fetch subgraph (with mode truncation)
        try:
            subgraph = await self.graph.get_neighborhood(
                transaction_id=transaction_id,
                mode=mode,
                as_of=timestamp,
                latency_budget=budget,
            )
            budget.checkpoint("subgraph_fetch")
        except Exception as e:
            logger.error(f"Failed to fetch subgraph for {transaction_id}: {e}")
            # Fallback: use fallback score
            return await self._fallback_score(transaction_id, mode, e, start_time)

        # Step 5: Assemble features (if needed)
        # Note: the graph.get_neighborhood already includes features.
        # We need to convert the HeteroData to Triton input format.
        # This step is simplified; in practice we'd have a feature assembler.
        input_tensors = await self._subgraph_to_tensors(subgraph, mode, budget)
        budget.checkpoint("feature_assembly")

        # Step 6: Model inference
        try:
            # For minimal mode, we might skip model and use rule-based fallback
            if mode == DegradationMode.FALLBACK:
                score = self.config.fallback_score
                cold_start_used = False
            else:
                output = await self.triton.infer(input_tensors)
                score = float(output.get("score", [[self.config.fallback_score]])[0][0])
                budget.checkpoint("model_inference")
                cold_start_used = False

                # Step 7: Cold start handling (if enabled and transaction is new)
                if self.config.enable_cold_start and self.cold_start and self._is_cold_start_candidate(transaction_id, score):
                    # Compute embedding from model (if we can extract)
                    # For now, we assume we have an embedding tensor from the model
                    # In a real system, we'd extract the last hidden layer.
                    embedding = await self._get_transaction_embedding(subgraph, output)
                    if embedding is not None:
                        await self.cold_start.record_embedding("transaction", transaction_id, embedding)
                        cold_start_used = True

        except Exception as e:
            logger.error(f"Model inference failed for {transaction_id}: {e}")
            score, cold_start_used = await self._fallback_score(transaction_id, mode, e, start_time)
            # but we already have start_time; we'll return later
            # We'll override the score but keep the latency.

        # Step 8: Cache the score
        await self._cache_score(cache_key, score)

        total_latency = (time.perf_counter() - start_time) * 1000

        # Update metrics
        if scoring_latency is not None:
            scoring_latency.labels(mode=mode.value).observe(total_latency / 1000)
        if scoring_mode_distribution is not None:
            scoring_mode_distribution.labels(mode=mode.value).inc()

        # Return result
        return {
            "score": score,
            "mode": mode.value,
            "latency_ms": total_latency,
            "from_cache": False,
            "cold_start_used": cold_start_used,
            "explanation": None,  # TODO: add explainability
        }

    # --------------------------------------------------------------------------
    # Internal helpers
    # --------------------------------------------------------------------------

    async def _get_cached_score(self, key: str) -> Optional[float]:
        """Get score from cache if not expired."""
        async with self._cache_lock:
            entry = self._score_cache.get(key)
            if entry and entry.expiry > time.time():
                return entry.score
            elif entry:
                del self._score_cache[key]
            return None

    async def _cache_score(self, key: str, score: float):
        """Store score in cache with TTL."""
        async with self._cache_lock:
            if len(self._score_cache) >= self.config.max_cache_size:
                # Evict oldest
                oldest = min(self._score_cache.items(), key=lambda x: x[1].timestamp)
                del self._score_cache[oldest[0]]
            self._score_cache[key] = ScoreCacheEntry(
                score=score,
                timestamp=time.time(),
                expiry=time.time() + self.config.cache_ttl_seconds,
            )

    async def _subgraph_to_tensors(
        self,
        subgraph: Any,
        mode: DegradationMode,
        budget: LatencyBudget,
    ) -> Dict[str, np.ndarray]:
        """
        Convert HeteroData subgraph to Triton input tensors.
        This is a simplified version; actual implementation depends on model input format.
        """
        # Placeholder: just return dummy tensors
        # In a real system, we would extract node features and edge indices.
        # For now, we assume the model expects:
        #   - transaction_features: [1, 12]
        #   - user_features: [1, 8]
        #   - device_features: [1, 6] (if present)
        #   - etc.
        # We'll build them from the subgraph data if available.

        # Example: extract transaction node features
        txn_features = np.zeros((1, 12), dtype=np.float32)
        if hasattr(subgraph, 'transaction') and hasattr(subgraph.transaction, 'x'):
            # subgraph.transaction.x is a torch tensor; convert to numpy
            txn_features = subgraph.transaction.x.detach().cpu().numpy()

        # For other node types, do similarly.
        input_tensors = {"transaction_features": txn_features}

        if hasattr(subgraph, 'user') and hasattr(subgraph.user, 'x'):
            input_tensors["user_features"] = subgraph.user.x.detach().cpu().numpy()

        if mode != DegradationMode.MINIMAL:
            if hasattr(subgraph, 'device') and hasattr(subgraph.device, 'x'):
                input_tensors["device_features"] = subgraph.device.x.detach().cpu().numpy()
            if hasattr(subgraph, 'ip') and hasattr(subgraph.ip, 'x'):
                input_tensors["ip_features"] = subgraph.ip.x.detach().cpu().numpy()
            if hasattr(subgraph, 'merchant') and hasattr(subgraph.merchant, 'x'):
                input_tensors["merchant_features"] = subgraph.merchant.x.detach().cpu().numpy()

        # Also include edge indices if needed
        # This is a simplified view.

        return input_tensors

    async def _get_transaction_embedding(
        self,
        subgraph: Any,
        inference_output: Dict[str, np.ndarray],
    ) -> Optional[np.ndarray]:
        """
        Extract embedding from the model output (if available).
        Placeholder: returns None.
        """
        # In a real system, the model would output an embedding layer.
        # For now, we don't support embedding extraction.
        return None

    def _is_cold_start_candidate(self, transaction_id: str, score: float) -> bool:
        """
        Determine if a transaction is a candidate for cold start indexing.
        Typically we want to index high-confidence frauds and low-confidence normals.
        """
        # Simple heuristic: score > 0.9 (fraud) or score < 0.1 (normal) are good candidates
        # But we also don't want to flood the index with too many transactions.
        # For simplicity, we index all transactions.
        return True

    async def _fallback_score(
        self,
        transaction_id: str,
        mode: DegradationMode,
        error: Exception,
        start_time: float,
    ) -> Tuple[float, bool]:
        """
        Fallback logic when primary scoring fails.
        """
        if scoring_fallback_triggered is not None:
            scoring_fallback_triggered.labels(mode=mode.value, error_type=type(error).__name__).inc()

        # Use the fallback handler (which may apply more sophisticated fallback)
        # But we'll just return the configured fallback score.
        score = self.config.fallback_score
        total_latency = (time.perf_counter() - start_time) * 1000
        # We don't want to cache fallback scores
        return score, False

    # --------------------------------------------------------------------------
    # Admin / diagnostics
    # --------------------------------------------------------------------------

    async def get_cache_stats(self) -> Dict[str, Any]:
        """Return current cache statistics."""
        async with self._cache_lock:
            return {
                "size": len(self._score_cache),
                "max_size": self.config.max_cache_size,
                "ttl_seconds": self.config.cache_ttl_seconds,
            }

    async def clear_cache(self):
        """Clear the score cache."""
        async with self._cache_lock:
            self._score_cache.clear()
        logger.info("Score cache cleared")

    async def close(self):
        """Clean up resources."""
        await self.triton.close()

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------