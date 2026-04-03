# features/computers.py — clean version (no FastAPI routes)
import time
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import numpy as np

from fraud_ring.features.store import FeatureStore, FeatureDescriptor
from fraud_ring.features.temporal import TemporalFeatureComputer, EventRecord, cyclical_time_features
from fraud_ring.sre.tracing import trace_span, get_tracer
from fraud_ring.graph.storage import MultiTierGraph, NodeData
from fraud_ring.graph.importance_sampler import ImportanceSampler

logger = logging.getLogger(__name__)
tracer = get_tracer(__name__)

@dataclass
class FeatureComputerConfig:
    """Configuration for the main feature computer."""
    temporal_node_types: List[str] = field(default_factory=lambda: ["user", "device", "ip", "merchant"])
    velocity_windows: List[int] = field(default_factory=lambda: [3600, 86400, 604800])
    include_mode_id: bool = True
    default_feature_vector: bool = True

class FeatureComputer:
    """
    Orchestrates feature retrieval from multiple sources.
    """
    def __init__(
        self,
        feature_store: FeatureStore,
        temporal_computer: TemporalFeatureComputer,
        graph: MultiTierGraph,
        importance_sampler: Optional[ImportanceSampler] = None,
        config: Optional[FeatureComputerConfig] = None,
    ):
        self.feature_store = feature_store
        self.temporal = temporal_computer
        self.graph = graph
        self.importance_sampler = importance_sampler or ImportanceSampler()
        self.config = config or FeatureComputerConfig()
        self.descriptors: Dict[str, FeatureDescriptor] = feature_store.descriptors

    async def get_transaction_features(
        self,
        transaction_id: str,
        user_id: str,
        device_id: str,
        ip_address: str,
        merchant_id: str,
        amount: float,
        timestamp: float,
        mode: Optional[str] = None,
        include_temporal: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        # ... (implement as before)
        # For now, we can keep a dummy implementation to avoid circular deps
        dummy_features = np.zeros(12, dtype=np.float32)
        return dummy_features, {}

    async def _get_node_features(
        self,
        node_type: str,
        node_id: str,
        as_of: float,
        mode: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        return None

    async def _compute_amount_zscore(self, user_id: str, amount: float, timestamp: float) -> float:
        return 0.0

    def _mode_to_float(self, mode: Optional[str]) -> float:
        if mode == "FULL":
            return 0.25
        elif mode == "DEGRADED":
            return 0.5
        elif mode == "MINIMAL":
            return 0.75
        else:
            return 0.25

    async def assemble_batch_features(
        self,
        transactions: List[Dict[str, Any]],
        as_of: float,
        mode: str = "FULL",
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        pass

    async def ingest_event(
        self,
        transaction_id: str,
        user_id: str,
        device_id: str,
        ip_address: str,
        merchant_id: str,
        amount: float,
        timestamp: float,
        is_fraud: Optional[bool] = None,
    ):
        event = EventRecord(
            event_id=transaction_id,
            timestamp=timestamp,
            amount=amount,
            is_fraud=is_fraud,
        )
        await self.temporal.record_event("user", user_id, event)
        await self.temporal.record_event("device", device_id, event)
        await self.temporal.record_event("ip", ip_address, event)
        await self.temporal.record_event("merchant", merchant_id, event)


async def create_feature_computer(
    feature_store: FeatureStore,
    graph: MultiTierGraph,
    config_dict: Optional[Dict[str, Any]] = None,
) -> FeatureComputer:
    """Create a fully initialized FeatureComputer."""
    from fraud_ring.features.temporal import TemporalFeatureComputer, TemporalConfig
    temporal_config = TemporalConfig()
    if config_dict and "temporal" in config_dict:
        for k, v in config_dict["temporal"].items():
            if hasattr(temporal_config, k):
                setattr(temporal_config, k, v)
    temporal = TemporalFeatureComputer(config=temporal_config, feature_store=feature_store)
    computer_config = FeatureComputerConfig()
    if config_dict:
        for k, v in config_dict.items():
            if hasattr(computer_config, k):
                setattr(computer_config, k, v)
    importance_sampler = None  # could be passed
    return FeatureComputer(feature_store, temporal, graph, importance_sampler, computer_config)

# End of file