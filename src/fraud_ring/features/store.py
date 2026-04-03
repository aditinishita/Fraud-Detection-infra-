# features/store.py
# v7 — Feature storage with point‑in‑time lookup and versioning

import time
import asyncio
import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, List, Any, Union, Tuple
from datetime import datetime, timedelta

import numpy as np

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.sre.metrics import graph_storage_operation_duration, graph_storage_errors
from fraud_ring.sre.tracing import trace_span, get_tracer
from fraud_ring.utils.watermark import WatermarkTracker
from fraud_ring.graph.storage import MultiTierGraph, NodeData

logger = logging.getLogger(__name__)
tracer = get_tracer(__name__)

# ------------------------------------------------------------------------------
# Feature schema version (incremented on incompatible changes)
# ------------------------------------------------------------------------------

FEATURE_SCHEMA_VERSION = "v5"   # matches v7 blueprint (mode_id added)

# ------------------------------------------------------------------------------
# Feature descriptor for each node type
# ------------------------------------------------------------------------------

@dataclass
class FeatureDescriptor:
    """Describes the features for a node type."""
    node_type: str
    feature_names: List[str]
    feature_dim: int
    version: str = FEATURE_SCHEMA_VERSION
    created_at: float = field(default_factory=time.time)

    def validate_vector(self, vec: np.ndarray) -> bool:
        """Check if vector matches expected dimension and type."""
        if not isinstance(vec, np.ndarray):
            return False
        if vec.shape != (self.feature_dim,):
            return False
        return True

# ------------------------------------------------------------------------------
# Feature store configuration
# ------------------------------------------------------------------------------

@dataclass
class FeatureStoreConfig:
    """Configuration for feature store."""
    cache_ttl_seconds: float = 300.0          # 5 minutes cache TTL
    max_cache_size: int = 100000               # max cached feature vectors
    enable_point_in_time: bool = True           # enforce point-in-time correctness
    allowed_lateness_seconds: float = 60.0      # for watermark

# ------------------------------------------------------------------------------
# Feature store implementation
# ------------------------------------------------------------------------------

class FeatureStore:
    """
    Provides point‑in‑time correct feature vectors for graph nodes.

    Features are stored in the underlying MultiTierGraph and cached locally.
    Supports retrieving features as of a specific timestamp (event time) to
    prevent future data leakage during training and evaluation.

    For streaming inference, it uses a watermark to determine if an event is
    too late and should be handled separately.
    """

    def __init__(
        self,
        graph: MultiTierGraph,
        config: Optional[FeatureStoreConfig] = None,
        descriptors: Optional[Dict[str, FeatureDescriptor]] = None,
    ):
        self.graph = graph
        self.config = config or FeatureStoreConfig()
        self.descriptors = descriptors or self._default_descriptors()

        # In-memory cache: key = f"{node_type}:{node_id}:{timestamp}"
        # But we might cache the latest version only. For point-in-time, we need versioned cache.
        # We'll use a simple LRU cache for recent feature vectors (keyed by node+time).
        self._cache: Dict[str, Tuple[np.ndarray, float]] = {}  # key -> (features, expiry)
        self._cache_lock = asyncio.Lock()

        # Watermark tracker for point-in-time correctness
        self.watermark = WatermarkTracker(
            allowed_lateness_seconds=self.config.allowed_lateness_seconds
        )

    def _default_descriptors(self) -> Dict[str, FeatureDescriptor]:
        """Create default feature descriptors for known node types."""
        # From v7 blueprint: transaction features = 12 dim (including mode_id)
        return {
            "transaction": FeatureDescriptor(
                node_type="transaction",
                feature_names=[
                    "amount_zscore", "velocity_1h", "velocity_24h",
                    "is_new_device", "is_new_ip", "is_high_risk_country",
                    "device_fraud_rate", "ip_fraud_rate", "merchant_fraud_rate",
                    "hour_sin", "hour_cos", "mode_id"
                ],
                feature_dim=12,
            ),
            "user": FeatureDescriptor(
                node_type="user",
                feature_names=[
                    "avg_amount_30d", "txn_count_30d", "chargeback_rate_30d",
                    "account_age_days", "is_email_verified", "has_phone",
                    "phone_fraud_rate", "email_domain_fraud_rate"
                ],
                feature_dim=8,
            ),
            "device": FeatureDescriptor(
                node_type="device",
                feature_names=[
                    "user_count_7d", "txn_count_7d", "fraud_txn_count_7d",
                    "fraud_rate_7d", "is_emulator", "is_rooted"
                ],
                feature_dim=6,
            ),
            "ip": FeatureDescriptor(
                node_type="ip",
                feature_names=[
                    "user_count_1h", "user_count_24h", "txn_count_1h", "txn_count_24h",
                    "fraud_rate_1h", "fraud_rate_24h", "is_proxy", "is_tor"
                ],
                feature_dim=8,
            ),
            "merchant": FeatureDescriptor(
                node_type="merchant",
                feature_names=[
                    "avg_amount_7d", "txn_count_7d", "chargeback_rate_7d",
                    "is_high_risk_category", "age_days"
                ],
                feature_dim=5,
            ),
            "phone": FeatureDescriptor(
                node_type="phone",
                feature_names=[
                    "user_count", "txn_count", "fraud_rate"
                ],
                feature_dim=3,
            ),
            "email_domain": FeatureDescriptor(
                node_type="email_domain",
                feature_names=[
                    "user_count", "txn_count", "fraud_rate"
                ],
                feature_dim=3,
            ),
        }

    # --------------------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------------------

    async def get_features(
        self,
        node_type: str,
        node_id: str,
        as_of: Optional[float] = None,
        use_cache: bool = True,
    ) -> Optional[np.ndarray]:
        """
        Get feature vector for a node as of a given timestamp.

        Args:
            node_type: Type of node (e.g., "user", "device").
            node_id: Unique identifier.
            as_of: Timestamp (Unix seconds) for point-in-time lookup.
                   If None, uses current time minus allowed lateness (watermark).
            use_cache: Whether to use in-memory cache.

        Returns:
            Feature vector as np.ndarray, or None if not found.
        """
        with trace_span("feature_store_get", {"node_type": node_type, "node_id": node_id}):
            # Determine effective timestamp
            if as_of is None:
                as_of = self.watermark.watermark() or (time.time() - self.config.allowed_lateness_seconds)

            # Check cache first
            cache_key = f"{node_type}:{node_id}:{as_of:.3f}"
            if use_cache:
                cached = await self._get_cached(cache_key)
                if cached is not None:
                    return cached

            # Fetch from graph storage (point-in-time)
            # In a real system, the graph storage should support historical queries.
            # For simplicity, we assume graph storage returns the latest state,
            # but we must ensure it's not newer than as_of. We'll use the node's timestamp.
            node = await self.graph.get_node(node_type, node_id)
            if node is None or node.deleted:
                return None

            # If node's timestamp is greater than as_of, we have a future leak.
            # In training, we should have already filtered such cases.
            # In inference, we might still get late events; we rely on watermark.
            if node.timestamp > as_of + 1e-6:  # allow small epsilon
                logger.debug(
                    f"Node {node_type}:{node_id} timestamp {node.timestamp} > as_of {as_of} "
                    f"— possible future data, returning None"
                )
                return None

            # Validate feature dimension
            desc = self.descriptors.get(node_type)
            if desc and not desc.validate_vector(node.features):
                logger.error(
                    f"Feature dimension mismatch for {node_type}:{node_id}: "
                    f"expected {desc.feature_dim}, got {node.features.shape}"
                )
                return None

            # Cache it
            if use_cache:
                await self._set_cached(cache_key, node.features)

            return node.features

    async def put_features(
        self,
        node_type: str,
        node_id: str,
        features: np.ndarray,
        timestamp: float,
        region: str,
    ) -> None:
        """
        Store or update feature vector for a node.

        Args:
            node_type: Type of node.
            node_id: Node identifier.
            features: Feature vector.
            timestamp: Event time (for versioning).
            region: Originating region (for vector clock).
        """
        with trace_span("feature_store_put", {"node_type": node_type, "node_id": node_id}):
            desc = self.descriptors.get(node_type)
            if desc and not desc.validate_vector(features):
                raise ValueError(
                    f"Feature dimension mismatch: expected {desc.feature_dim}, got {features.shape}"
                )

            # Create NodeData
            node = NodeData(
                node_id=node_id,
                node_type=node_type,
                features=features,
                timestamp=timestamp,
                degree=0,  # will be updated separately
                deleted=False,
            )
            # Store in graph
            await self.graph.put_node(node, region, timestamp)

            # Invalidate cache for this node (any as_of)
            await self._invalidate_node_cache(node_type, node_id)

    async def get_node_degree(self, node_type: str, node_id: str) -> int:
        """Get current degree of a node (number of incident edges)."""
        return await self.graph.get_node_degree(node_type, node_id)

    # --------------------------------------------------------------------------
    # Cache management
    # --------------------------------------------------------------------------

    async def _get_cached(self, key: str) -> Optional[np.ndarray]:
        """Retrieve from cache if not expired."""
        async with self._cache_lock:
            if key in self._cache:
                vec, expiry = self._cache[key]
                if expiry > time.time():
                    return vec
                else:
                    del self._cache[key]
            return None

    async def _set_cached(self, key: str, vec: np.ndarray):
        """Store in cache with TTL."""
        async with self._cache_lock:
            if len(self._cache) >= self.config.max_cache_size:
                # Simple eviction: remove oldest by expiry
                # For simplicity, just clear 10% oldest
                sorted_keys = sorted(self._cache.keys(), key=lambda k: self._cache[k][1])
                for old_key in sorted_keys[:len(self._cache)//10]:
                    del self._cache[old_key]
            expiry = time.time() + self.config.cache_ttl_seconds
            self._cache[key] = (vec, expiry)

    async def _invalidate_node_cache(self, node_type: str, node_id: str):
        """Remove all cache entries for a given node (any timestamp)."""
        prefix = f"{node_type}:{node_id}:"
        async with self._cache_lock:
            keys_to_delete = [k for k in self._cache if k.startswith(prefix)]
            for k in keys_to_delete:
                del self._cache[k]

    # --------------------------------------------------------------------------
    # Watermark integration
    # --------------------------------------------------------------------------

    def update_watermark(self, event_time: float):
        """Update watermark with a new event timestamp."""
        self.watermark.update(event_time)

    def current_watermark(self) -> Optional[float]:
        """Get current watermark value."""
        return self.watermark.watermark()

    def is_late(self, event_time: float) -> bool:
        """Check if an event time is late relative to current watermark."""
        return self.watermark.is_late(event_time)

    # --------------------------------------------------------------------------
    # Batch feature retrieval (for training)
    # --------------------------------------------------------------------------

    async def get_features_batch(
        self,
        nodes: List[Tuple[str, str]],  # (node_type, node_id)
        as_of: float,
    ) -> Dict[Tuple[str, str], Optional[np.ndarray]]:
        """
        Get features for multiple nodes as of the same timestamp.
        Used in training dataloaders.
        """
        tasks = [self.get_features(nt, nid, as_of, use_cache=True) for nt, nid in nodes]
        results = await asyncio.gather(*tasks)
        return {nodes[i]: results[i] for i in range(len(nodes))}

    # --------------------------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------------------------

    async def close(self):
        """Release resources."""
        # Graph storage is managed externally; we don't close it here.
        pass

# ------------------------------------------------------------------------------
# Factory function
# ------------------------------------------------------------------------------

async def create_feature_store(
    graph: MultiTierGraph,
    config_dict: Optional[Dict[str, Any]] = None,
) -> FeatureStore:
    """Create FeatureStore with optional configuration."""
    config = FeatureStoreConfig()
    if config_dict:
        for k, v in config_dict.items():
            if hasattr(config, k):
                setattr(config, k, v)
    return FeatureStore(graph, config)

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------