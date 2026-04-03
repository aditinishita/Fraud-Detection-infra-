# graph/partitioning.py
# v7 — Entity-affinity partitioning for graph storage and Kafka

import hashlib
import mmh3
from typing import Dict, Optional, Tuple, Union

# ------------------------------------------------------------------------------
# MurmurHash3-based partition assignment (stable across restarts)
# ------------------------------------------------------------------------------

def get_partition_for_entity(
    entity_type: str,
    entity_id: str,
    num_partitions: int,
    salt: Optional[str] = None
) -> int:
    """
    Stable partition assignment using murmur3 hash.

    Args:
        entity_type: Type of entity (e.g., "user", "device", "ip").
        entity_id: Unique identifier of the entity.
        num_partitions: Total number of partitions (must be > 0).
        salt: Optional salt to mix into the hash (for testing or namespace isolation).

    Returns:
        Partition index in range [0, num_partitions).
    """
    if num_partitions <= 0:
        raise ValueError("num_partitions must be positive")

    # Create composite key: entity_type:entity_id[:salt]
    key = f"{entity_type}:{entity_id}"
    if salt:
        key = f"{key}:{salt}"

    # Use murmur3 for fast, well-distributed hash
    hash_val = mmh3.hash(key.encode('utf-8'), signed=False)
    return hash_val % num_partitions

def get_kafka_partition(
    entity_type: str,
    entity_id: str,
    topic: str,
    kafka_config: Optional[Dict[str, int]] = None
) -> int:
    """
    Get the Kafka partition for a given entity and topic.

    Uses the same hashing scheme as get_partition_for_entity, but may apply
    topic-specific partition counts. This function should be used by Kafka
    producers to route messages with entity-affinity.

    Args:
        entity_type: Type of entity (e.g., "user").
        entity_id: Entity identifier.
        topic: Kafka topic name.
        kafka_config: Optional dict mapping topic -> num_partitions.
                      If not provided, assumes a default partition count per topic
                      (should be configured globally).

    Returns:
        Kafka partition index.
    """
    # In practice, partition counts are defined in utils/kafka_topology.py.
    # Here we just delegate to a central registry; for simplicity we'll
    # accept an override or raise if not available.
    from fraud_ring.utils.kafka_topology import get_topic_partitions
    try:
        num_partitions = get_topic_partitions(topic)
    except ImportError:
        # Fallback: use a default if the module isn't available (e.g., during testing)
        # This should not happen in production.
        num_partitions = 64  # reasonable default
        # But warn
        import warnings
        warnings.warn("kafka_topology not available, using default partition count")
    except KeyError:
        raise ValueError(f"Unknown Kafka topic: {topic}")

    return get_partition_for_entity(entity_type, entity_id, num_partitions)

# ------------------------------------------------------------------------------
# GraphPartitioner: assigns graph nodes to storage shards
# ------------------------------------------------------------------------------

class GraphPartitioner:
    """
    Partitions graph nodes across storage instances (shards).

    Ensures that all data for a given entity (user, device, etc.) is colocated
    in the same storage shard, aligning with Kafka entity-affinity partitioning
    to minimize cross-shard communication.
    """

    def __init__(self, num_shards: int, salt: Optional[str] = None):
        """
        Args:
            num_shards: Number of graph storage shards.
            salt: Optional salt to ensure independent partitioning from Kafka.
        """
        if num_shards <= 0:
            raise ValueError("num_shards must be positive")
        self.num_shards = num_shards
        self.salt = salt

    def get_shard(self, node_type: str, node_id: str) -> int:
        """
        Return the shard index for a given node.

        The result is stable across calls and independent of other parameters.
        """
        return get_partition_for_entity(
            node_type, node_id, self.num_shards, salt=self.salt
        )

    def get_all_shards(self) -> range:
        """Return an iterable of all shard indices."""
        return range(self.num_shards)

    def is_local(self, node_type: str, node_id: str, local_shard: int) -> bool:
        """Check if a node belongs to the given local shard."""
        return self.get_shard(node_type, node_id) == local_shard

    def get_shard_for_key(self, composite_key: str) -> int:
        """
        Alternative: compute shard from a pre-combined key string.
        Useful when the caller already has a key like "user:abc123".
        """
        # We can split on first colon to extract type and id, but for simplicity
        # we just hash the whole key.
        # However, to maintain consistency, we'd need to replicate the logic.
        # Better to require type and id separately.
        raise NotImplementedError("Use get_shard with explicit type and id")

# ------------------------------------------------------------------------------
# Example: default partitioner for the system (singleton)
# ------------------------------------------------------------------------------

_DEFAULT_PARTITIONER: Optional[GraphPartitioner] = None

def get_default_partitioner(num_shards: Optional[int] = None) -> GraphPartitioner:
    """
    Get or create the default graph partitioner.
    In production, num_shards should be set once from configuration.
    """
    global _DEFAULT_PARTITIONER
    if _DEFAULT_PARTITIONER is None:
        if num_shards is None:
            # Try to read from environment, else use a sensible default
            import os
            num_shards = int(os.environ.get("GRAPH_SHARDS", "64"))
        _DEFAULT_PARTITIONER = GraphPartitioner(num_shards)
    return _DEFAULT_PARTITIONER

# ------------------------------------------------------------------------------
# Utilities for checking colocation
# ------------------------------------------------------------------------------

def assert_colocated(
    node_type: str,
    node_id: str,
    partitioner: GraphPartitioner,
    expected_shard: int
) -> bool:
    """Assert that a node belongs to expected_shard (for testing)."""
    actual = partitioner.get_shard(node_type, node_id)
    if actual != expected_shard:
        raise ValueError(
            f"Node {node_type}:{node_id} expected in shard {expected_shard}, "
            f"but got {actual}"
        )
    return True

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------