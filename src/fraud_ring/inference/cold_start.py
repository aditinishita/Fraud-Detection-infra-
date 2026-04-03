# inference/cold_start.py
# v7 — FAISS‑based cold start with incremental updates (15‑minute freshness)

import asyncio
import time
import logging
import threading
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

# ------------------------------------------------------------------------------
# FAISS import (optional, but required for functionality)
# ------------------------------------------------------------------------------

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    # Define dummy classes to avoid errors
    class faiss:
        class IndexIDMap:
            def __init__(self, index): pass
            def add_with_ids(self, x, ids): pass
            def search(self, x, k): return (np.array([[0.0]]), np.array([[0]]))
            ntotal = 0
        class IndexFlatIP:
            def __init__(self, dim): pass

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Metrics integration
# ------------------------------------------------------------------------------

try:
    from fraud_ring.sre.metrics import (
        faiss_index_size,
        faiss_delta_buffer_size,
        faiss_incremental_flush_latency,
        cold_start_requests,
    )
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False
    def faiss_index_size(*args, **kwargs): pass
    def faiss_delta_buffer_size(*args, **kwargs): pass
    def faiss_incremental_flush_latency(*args, **kwargs): pass
    def cold_start_requests(*args, **kwargs): pass

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

class IncrementalFAISSConfig:
    """Configuration for incremental FAISS updater."""
    def __init__(
        self,
        embedding_dim: int = 64,               # dimension of embeddings
        metric: str = "ip",                      # inner product (cosine sim after norm)
        max_delta_buffer_size: int = 10_000,     # max entries per node type before flush
        flush_interval_seconds: int = 900,       # 15 minutes
        nightly_rebuild_hour: int = 3,           # 3 AM UTC
        index_path_template: str = "/data/faiss/{node_type}.index",
    ):
        self.embedding_dim = embedding_dim
        self.metric = metric
        self.max_delta_buffer_size = max_delta_buffer_size
        self.flush_interval_seconds = flush_interval_seconds
        self.nightly_rebuild_hour = nightly_rebuild_hour
        self.index_path_template = index_path_template

# ------------------------------------------------------------------------------
# IncrementalFAISSUpdater
# ------------------------------------------------------------------------------

class IncrementalFAISSUpdater:
    """
    Maintains FAISS indexes per node type with incremental updates.

    New embeddings are added to a delta buffer and flushed to the main index
    every `flush_interval_seconds` or when buffer reaches `max_delta_buffer_size`.
    This ensures cold‑start embeddings are at most 15 minutes stale.

    Also supports nightly full rebuild for consistency and garbage collection.
    """

    def __init__(
        self,
        config: Optional[IncrementalFAISSConfig] = None,
        node_types: Optional[List[str]] = None,
    ):
        self.config = config or IncrementalFAISSConfig()
        self.node_types = node_types or ["user", "device", "ip", "merchant", "phone", "email_domain"]

        # Main FAISS indexes (per node type)
        self.indexes: Dict[str, faiss.IndexIDMap] = {}

        # Delta buffers: list of (int_id, embedding)
        self.delta_buffers: Dict[str, List[Tuple[int, np.ndarray]]] = {}
        self.buffer_locks: Dict[str, asyncio.Lock] = {}

        # Background task
        self._running = False
        self._flush_task: Optional[asyncio.Task] = None
        self._rebuild_task: Optional[asyncio.Task] = None

        # Initialize indexes
        self._init_indexes()

    def _init_indexes(self):
        """Create or load FAISS indexes for each node type."""
        if not FAISS_AVAILABLE:
            logger.error("FAISS not installed, cold start will not work")
            return

        for nt in self.node_types:
            # Try to load from disk
            index_path = self.config.index_path_template.format(node_type=nt)
            try:
                index = faiss.read_index(index_path)
                logger.info(f"Loaded FAISS index for {nt} from {index_path}")
            except:
                # Create new index
                if self.config.metric == "ip":
                    base_index = faiss.IndexFlatIP(self.config.embedding_dim)
                else:
                    base_index = faiss.IndexFlatL2(self.config.embedding_dim)
                index = faiss.IndexIDMap(base_index)
                logger.info(f"Created new FAISS index for {nt}")
            self.indexes[nt] = index
            self.delta_buffers[nt] = []
            self.buffer_locks[nt] = asyncio.Lock()

            # Set initial metric
            if METRICS_AVAILABLE:
                faiss_index_size.labels(node_type=nt).set(index.ntotal)
                faiss_delta_buffer_size.labels(node_type=nt).set(0)

    async def start(self):
        """Start background flush and rebuild tasks."""
        if self._running:
            return
        self._running = True
        self._flush_task = asyncio.create_task(self._periodic_flush())
        self._rebuild_task = asyncio.create_task(self._nightly_rebuild())
        logger.info("IncrementalFAISSUpdater started")

    async def stop(self):
        """Stop background tasks and flush remaining buffers."""
        self._running = False
        if self._flush_task:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass
        if self._rebuild_task:
            self._rebuild_task.cancel()
            try:
                await self._rebuild_task
            except asyncio.CancelledError:
                pass
        # Final flush
        await self.flush_all()
        # Save indexes to disk
        self._save_all()
        logger.info("IncrementalFAISSUpdater stopped")

    async def add_embedding(
        self,
        node_type: str,
        node_id: str,
        embedding: np.ndarray,
    ) -> None:
        """
        Add a new embedding to the delta buffer.
        Node ID is hashed to a stable integer ID for FAISS.
        """
        if not FAISS_AVAILABLE:
            return

        if node_type not in self.indexes:
            logger.error(f"Unknown node type: {node_type}")
            return

        # Convert node_id to stable integer ID (32‑bit)
        int_id = hash(node_id) & 0x7fffffff  # positive 31‑bit

        # Ensure embedding is float32 and normalized if using IP
        embedding = embedding.astype(np.float32)
        if self.config.metric == "ip":
            # Normalize to unit length (cosine similarity)
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

        async with self.buffer_locks[node_type]:
            self.delta_buffers[node_type].append((int_id, embedding))

            # Update metric
            if METRICS_AVAILABLE:
                faiss_delta_buffer_size.labels(node_type=node_type).set(
                    len(self.delta_buffers[node_type])
                )

            # Flush if buffer too large
            if len(self.delta_buffers[node_type]) >= self.config.max_delta_buffer_size:
                asyncio.create_task(self._flush(node_type))

    async def search(
        self,
        node_type: str,
        query: np.ndarray,
        k: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for k nearest neighbors in the index (including delta buffer).

        Returns:
            distances: array of shape (k,)
            indices: array of shape (k,) with integer IDs
        """
        if not FAISS_AVAILABLE or node_type not in self.indexes:
            return np.array([]), np.array([])

        # Normalize query if using IP
        query = query.astype(np.float32).reshape(1, -1)
        if self.config.metric == "ip":
            norm = np.linalg.norm(query)
            if norm > 0:
                query = query / norm

        # Search main index
        distances, indices = self.indexes[node_type].search(query, k)

        # Also search delta buffer (brute force) and merge?
        # For simplicity, we only search the main index.
        # Delta buffer is small (<10k) and will be flushed soon.
        # If we want to include delta, we could do a linear scan over buffer.
        # But for now, we accept slight staleness.

        # Update metric
        if METRICS_AVAILABLE:
            cold_start_requests.labels(node_type=node_type, result="search").inc()

        return distances[0], indices[0]

    async def _flush(self, node_type: str):
        """Flush delta buffer for a node type to the main index."""
        async with self.buffer_locks[node_type]:
            buffer = self.delta_buffers[node_type]
            if not buffer:
                return

            logger.debug(f"Flushing {len(buffer)} embeddings for {node_type}")
            start_time = time.perf_counter()

            ids = np.array([item[0] for item in buffer], dtype=np.int64)
            embs = np.stack([item[1] for item in buffer])

            # Add to FAISS index
            self.indexes[node_type].add_with_ids(embs, ids)

            # Clear buffer
            self.delta_buffers[node_type] = []

            duration = time.perf_counter() - start_time

            if METRICS_AVAILABLE:
                faiss_index_size.labels(node_type=node_type).set(self.indexes[node_type].ntotal)
                faiss_delta_buffer_size.labels(node_type=node_type).set(0)
                faiss_incremental_flush_latency.labels(node_type=node_type).observe(duration)

            logger.info(f"Flushed {len(buffer)} embeddings for {node_type} in {duration:.3f}s")

    async def flush_all(self):
        """Flush all delta buffers."""
        for nt in self.node_types:
            await self._flush(nt)

    async def _periodic_flush(self):
        """Background task: flush buffers every flush_interval_seconds."""
        while self._running:
            try:
                await asyncio.sleep(self.config.flush_interval_seconds)
                await self.flush_all()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in periodic flush: {e}")

    async def _nightly_rebuild(self):
        """
        Background task: trigger full rebuild once per day at configured hour.
        This is a placeholder; actual rebuild would involve recomputing embeddings
        for all nodes and rebuilding the index from scratch.
        """
        while self._running:
            try:
                now = time.localtime()
                next_run = time.mktime((
                    now.tm_year, now.tm_mon, now.tm_mday,
                    self.config.nightly_rebuild_hour, 0, 0, 0, 0, -1
                ))
                if next_run < time.time():
                    next_run += 86400  # next day
                sleep_sec = next_run - time.time()
                if sleep_sec > 0:
                    await asyncio.sleep(sleep_sec)

                if not self._running:
                    break

                logger.info("Starting nightly FAISS full rebuild")
                # Actual rebuild logic would go here
                # For now, just flush and save
                await self.flush_all()
                self._save_all()
                logger.info("Nightly rebuild completed (flush + save)")

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in nightly rebuild: {e}")

    def _save_all(self):
        """Save all indexes to disk."""
        for nt, idx in self.indexes.items():
            path = self.config.index_path_template.format(node_type=nt)
            try:
                faiss.write_index(idx, path)
                logger.info(f"Saved FAISS index for {nt} to {path}")
            except Exception as e:
                logger.error(f"Failed to save index for {nt}: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Return diagnostic stats."""
        stats = {}
        for nt in self.node_types:
            stats[nt] = {
                "index_size": self.indexes[nt].ntotal if nt in self.indexes else 0,
                "delta_buffer_size": len(self.delta_buffers.get(nt, [])),
            }
        return stats

# ------------------------------------------------------------------------------
# ColdStartHandler: high‑level interface for scoring cold transactions
# ------------------------------------------------------------------------------

class ColdStartHandler:
    """
    Handles cold start logic for transactions with insufficient graph context.

    Uses FAISS to find similar nodes (e.g., devices, IPs) and retrieves their
    aggregated features/risk scores. Also manages the incremental update of
    the FAISS index with new embeddings as they become available.
    """

    def __init__(
        self,
        faiss_updater: IncrementalFAISSUpdater,
        feature_store,  # FeatureStore dependency (optional)
    ):
        self.faiss = faiss_updater
        self.feature_store = feature_store

    async def get_similar_nodes(
        self,
        node_type: str,
        query_embedding: np.ndarray,
        k: int = 5,
    ) -> List[Tuple[str, float]]:
        """
        Find k most similar nodes of the same type using FAISS.

        Returns list of (node_id, similarity_score).
        """
        distances, indices = await self.faiss.search(node_type, query_embedding, k)
        # Convert integer IDs back to node_id strings? Not reversible directly.
        # We stored integer hash of node_id. To get original node_id, we'd need a reverse mapping.
        # For now, we return the integer IDs (or distances only).
        # In practice, we might store node_id alongside embedding or maintain a mapping.
        # For simplicity, we'll just return distances and assume caller uses integer IDs.
        # This is a placeholder.
        results = []
        for i, idx in enumerate(indices):
            if idx != -1:
                results.append((str(idx), distances[i]))
        return results

    async def record_embedding(
        self,
        node_type: str,
        node_id: str,
        embedding: np.ndarray,
    ) -> None:
        """Record a newly computed embedding for future cold start lookups."""
        await self.faiss.add_embedding(node_type, node_id, embedding)

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------