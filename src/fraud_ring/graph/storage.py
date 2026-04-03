# graph/storage.py
# v7 — Multi‑tier graph storage (hot=Redis, warm=disk/RocksDB, cold=S3)

import asyncio
import json
import pickle
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set, Tuple, Union
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# ------------------------------------------------------------------------------
# Optional imports with graceful fallback
# ------------------------------------------------------------------------------

# Redis
try:
    import redis.asyncio as redis
    import redis.asyncio.sentinel
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    # Dummy class to avoid errors
    class redis:
        class Redis:
            def __init__(self, *args, **kwargs): pass
            async def get(self, key): return None
            async def set(self, key, value): pass
            async def delete(self, key): pass
            async def exists(self, key): return 0
            async def expire(self, key, time): pass
        class ConnectionPool: pass

# RocksDB (for warm tier)
try:
    import rocksdb
    ROCKSDB_AVAILABLE = True
except ImportError:
    ROCKSDB_AVAILABLE = False
    rocksdb = None

# Boto3 / S3 (for cold tier)
try:
    import boto3
    import botocore
    S3_AVAILABLE = True
except ImportError:
    S3_AVAILABLE = False
    boto3 = None

# PyArrow (for serialization)
try:
    import pyarrow as pa
    import pyarrow.ipc as pa_ipc
    PYARROW_AVAILABLE = True
except ImportError:
    PYARROW_AVAILABLE = False
    pa = None

# Internal imports
from fraud_ring.sre.metrics import (
    graph_storage_operation_duration,
    graph_storage_errors,
    graph_redis_cache_size,
)
from fraud_ring.sre.tracing import trace_span, get_tracer
from fraud_ring.utils.retry_policy import retry_async, retry_sync
from fraud_ring.graph.partitioning import GraphPartitioner, get_default_partitioner
from fraud_ring.graph.conflict_resolver import ConflictResolver, VectorClock, ResolutionStrategy

logger = logging.getLogger(__name__)
tracer = get_tracer(__name__)

# ------------------------------------------------------------------------------
# Data structures
# ------------------------------------------------------------------------------

@dataclass
class NodeData:
    """Represents a graph node with its features and metadata."""
    node_id: str
    node_type: str
    features: np.ndarray          # feature vector
    timestamp: float               # last update time
    degree: int = 0                 # current degree (may be stale)
    vector_clock: Optional[VectorClock] = None
    deleted: bool = False

@dataclass
class EdgeData:
    """Represents a graph edge."""
    src_id: str
    dst_id: str
    edge_type: str
    timestamp: float
    features: Optional[np.ndarray] = None
    vector_clock: Optional[VectorClock] = None
    deleted: bool = False

@dataclass
class NeighborEntry:
    """Entry for a neighbor in adjacency list."""
    neighbor_id: str
    neighbor_type: str
    edge_type: str
    edge_timestamp: float
    edge_features: Optional[np.ndarray] = None
    neighbor_degree: int = 0        # included for importance sampling

# ------------------------------------------------------------------------------
# Base Storage Interface
# ------------------------------------------------------------------------------

class GraphStorage(ABC):
    """Abstract base for all graph storage tiers."""

    @abstractmethod
    async def get_node(self, node_type: str, node_id: str) -> Optional[NodeData]:
        pass

    @abstractmethod
    async def put_node(self, node: NodeData) -> None:
        pass

    @abstractmethod
    async def delete_node(self, node_type: str, node_id: str) -> None:
        pass

    @abstractmethod
    async def get_edge(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str) -> Optional[EdgeData]:
        pass

    @abstractmethod
    async def put_edge(self, edge: EdgeData) -> None:
        pass

    @abstractmethod
    async def delete_edge(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str) -> None:
        pass

    @abstractmethod
    async def get_neighbors(
        self,
        node_type: str,
        node_id: str,
        edge_types: Optional[List[str]] = None,
        limit: int = 1000
    ) -> List[NeighborEntry]:
        pass

    @abstractmethod
    async def get_node_degree(self, node_type: str, node_id: str) -> int:
        pass

    @abstractmethod
    async def close(self):
        pass

# ------------------------------------------------------------------------------
# Hot Tier: Redis (in‑memory, low latency)
# ------------------------------------------------------------------------------

class HotTierStorage(GraphStorage):
    """Redis‑based hot storage for active graph data."""

    def __init__(
        self,
        redis_client: redis.Redis,
        partitioner: GraphPartitioner,
        ttl_seconds: int = 86400,          # 24h default TTL
    ):
        if not REDIS_AVAILABLE:
            raise RuntimeError("redis.asyncio not installed")
        self.redis = redis_client
        self.partitioner = partitioner
        self.ttl = ttl_seconds
        self._node_key_prefix = "node"
        self._edge_key_prefix = "edge"
        self._adj_key_prefix = "adj"

    def _node_key(self, node_type: str, node_id: str) -> str:
        return f"{self._node_key_prefix}:{node_type}:{node_id}"

    def _edge_key(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str) -> str:
        return f"{self._edge_key_prefix}:{src_type}:{src_id}:{edge_type}:{dst_type}:{dst_id}"

    def _adj_key(self, node_type: str, node_id: str) -> str:
        return f"{self._adj_key_prefix}:{node_type}:{node_id}"

    @retry_async(max_attempts=3, base_delay=0.01)
    async def get_node(self, node_type: str, node_id: str) -> Optional[NodeData]:
        with trace_span("hot_get_node", {"node_type": node_type, "node_id": node_id}):
            key = self._node_key(node_type, node_id)
            try:
                data = await self.redis.get(key)
                if data is None:
                    return None
                # Deserialize
                obj = pickle.loads(data)
                if obj.get("deleted"):
                    return None
                return NodeData(
                    node_id=node_id,
                    node_type=node_type,
                    features=np.array(obj["features"]),
                    timestamp=obj["timestamp"],
                    degree=obj.get("degree", 0),
                    vector_clock=VectorClock.from_json(obj["vector_clock"]) if obj.get("vector_clock") else None,
                )
            except Exception as e:
                graph_storage_errors.labels(operation="get_node", tier="hot").inc()
                logger.error(f"Redis get_node error: {e}")
                raise

    @retry_async(max_attempts=3, base_delay=0.01)
    async def put_node(self, node: NodeData) -> None:
        with trace_span("hot_put_node", {"node_type": node.node_type, "node_id": node.node_id}):
            key = self._node_key(node.node_type, node.node_id)
            obj = {
                "features": node.features.tolist(),
                "timestamp": node.timestamp,
                "degree": node.degree,
                "vector_clock": node.vector_clock.to_json() if node.vector_clock else None,
                "deleted": node.deleted,
            }
            try:
                await self.redis.set(key, pickle.dumps(obj), ex=self.ttl)
                # Update adjacency list index? That's handled separately by write_coordinator.
            except Exception as e:
                graph_storage_errors.labels(operation="put_node", tier="hot").inc()
                logger.error(f"Redis put_node error: {e}")
                raise

    async def delete_node(self, node_type: str, node_id: str) -> None:
        """Delete a node from Redis."""
        key = self._node_key(node_type, node_id)
        await self.redis.delete(key)

    @retry_async(max_attempts=3, base_delay=0.01)
    async def get_edge(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str) -> Optional[EdgeData]:
        key = self._edge_key(src_type, src_id, edge_type, dst_type, dst_id)
        data = await self.redis.get(key)
        if data is None:
            return None
        obj = pickle.loads(data)
        if obj.get("deleted"):
            return None
        return EdgeData(
            src_id=src_id,
            dst_id=dst_id,
            edge_type=edge_type,
            timestamp=obj["timestamp"],
            features=np.array(obj["features"]) if obj.get("features") else None,
            vector_clock=VectorClock.from_json(obj["vector_clock"]) if obj.get("vector_clock") else None,
        )

    @retry_async(max_attempts=3, base_delay=0.01)
    async def put_edge(self, edge: EdgeData) -> None:
        # Simplified – in practice you'd need src_type, dst_type
        # We'll assume edge has src_type and dst_type as attributes.
        # For brevity, we'll store the edge as a serialized object.
        key = self._edge_key(
            edge.src_id.split(':')[0] if ':' in edge.src_id else 'unknown',
            edge.src_id,
            edge.edge_type,
            edge.dst_id.split(':')[0] if ':' in edge.dst_id else 'unknown',
            edge.dst_id
        )
        obj = {
            "timestamp": edge.timestamp,
            "features": edge.features.tolist() if edge.features is not None else None,
            "vector_clock": edge.vector_clock.to_json() if edge.vector_clock else None,
            "deleted": edge.deleted,
        }
        await self.redis.set(key, pickle.dumps(obj), ex=self.ttl)

    async def delete_edge(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str) -> None:
        """Delete an edge from Redis."""
        key = self._edge_key(src_type, src_id, edge_type, dst_type, dst_id)
        await self.redis.delete(key)

    @retry_async(max_attempts=3, base_delay=0.01)
    async def get_neighbors(
        self,
        node_type: str,
        node_id: str,
        edge_types: Optional[List[str]] = None,
        limit: int = 1000
    ) -> List[NeighborEntry]:
        with trace_span("hot_get_neighbors", {"node_type": node_type, "node_id": node_id}):
            key = self._adj_key(node_type, node_id)
            try:
                data = await self.redis.get(key)
                if data is None:
                    return []
                obj = pickle.loads(data)
                neighbors = []
                for entry in obj:
                    if len(entry) == 4:
                        n_type, n_id, e_type, ts = entry
                        features = None
                    else:
                        n_type, n_id, e_type, ts, features = entry
                    deg = await self.get_node_degree(n_type, n_id)
                    neighbors.append(NeighborEntry(
                        neighbor_id=n_id,
                        neighbor_type=n_type,
                        edge_type=e_type,
                        edge_timestamp=ts,
                        edge_features=np.array(features) if features else None,
                        neighbor_degree=deg,
                    ))
                if edge_types:
                    neighbors = [n for n in neighbors if n.edge_type in edge_types]
                if limit and len(neighbors) > limit:
                    neighbors = neighbors[:limit]
                return neighbors
            except Exception as e:
                graph_storage_errors.labels(operation="get_neighbors", tier="hot").inc()
                logger.error(f"Redis get_neighbors error: {e}")
                raise

    @retry_async(max_attempts=3, base_delay=0.01)
    async def get_node_degree(self, node_type: str, node_id: str) -> int:
        node = await self.get_node(node_type, node_id)
        if node:
            return node.degree
        neighbors = await self.get_neighbors(node_type, node_id, limit=10000)
        return len(neighbors)

    async def close(self):
        await self.redis.close()

# ------------------------------------------------------------------------------
# Warm Tier: RocksDB (disk‑based, for less active data)
# ------------------------------------------------------------------------------

class WarmTierStorage(GraphStorage):
    """RocksDB‑based warm storage."""

    def __init__(self, db_path: str, partitioner: GraphPartitioner):
        if not ROCKSDB_AVAILABLE:
            raise RuntimeError("rocksdb not installed")
        self.db = rocksdb.DB(db_path, rocksdb.Options(create_if_missing=True))
        self.partitioner = partitioner
        self.executor = ThreadPoolExecutor(max_workers=4)  # for blocking ops

    def _node_key(self, node_type: str, node_id: str) -> bytes:
        return f"n:{node_type}:{node_id}".encode()

    def _edge_key(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str) -> bytes:
        return f"e:{src_type}:{src_id}:{edge_type}:{dst_type}:{dst_id}".encode()

    def _adj_key(self, node_type: str, node_id: str) -> bytes:
        return f"a:{node_type}:{node_id}".encode()

    async def get_node(self, node_type: str, node_id: str) -> Optional[NodeData]:
        loop = asyncio.get_event_loop()
        key = self._node_key(node_type, node_id)
        try:
            data = await loop.run_in_executor(self.executor, self.db.get, key)
            if data is None:
                return None
            obj = pickle.loads(data)
            if obj.get("deleted"):
                return None
            return NodeData(
                node_id=node_id,
                node_type=node_type,
                features=np.array(obj["features"]),
                timestamp=obj["timestamp"],
                degree=obj.get("degree", 0),
                vector_clock=VectorClock.from_json(obj["vector_clock"]) if obj.get("vector_clock") else None,
            )
        except Exception as e:
            graph_storage_errors.labels(operation="get_node", tier="warm").inc()
            logger.error(f"RocksDB get_node error: {e}")
            raise

    async def put_node(self, node: NodeData) -> None:
        loop = asyncio.get_event_loop()
        key = self._node_key(node.node_type, node.node_id)
        obj = {
            "features": node.features.tolist(),
            "timestamp": node.timestamp,
            "degree": node.degree,
            "vector_clock": node.vector_clock.to_json() if node.vector_clock else None,
            "deleted": node.deleted,
        }
        try:
            await loop.run_in_executor(self.executor, self.db.put, key, pickle.dumps(obj))
        except Exception as e:
            graph_storage_errors.labels(operation="put_node", tier="warm").inc()
            logger.error(f"RocksDB put_node error: {e}")
            raise

    async def delete_node(self, node_type: str, node_id: str) -> None:
        """Delete a node from RocksDB."""
        key = self._node_key(node_type, node_id)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self.executor, self.db.delete, key)

    async def get_edge(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str) -> Optional[EdgeData]:
        loop = asyncio.get_event_loop()
        key = self._edge_key(src_type, src_id, edge_type, dst_type, dst_id)
        data = await loop.run_in_executor(self.executor, self.db.get, key)
        if data is None:
            return None
        obj = pickle.loads(data)
        if obj.get("deleted"):
            return None
        return EdgeData(
            src_id=src_id,
            dst_id=dst_id,
            edge_type=edge_type,
            timestamp=obj["timestamp"],
            features=np.array(obj["features"]) if obj.get("features") else None,
            vector_clock=VectorClock.from_json(obj["vector_clock"]) if obj.get("vector_clock") else None,
        )

    async def put_edge(self, edge: EdgeData) -> None:
        # Similar to put_node, but with edge key
        # We need src_type, dst_type – assume edge has attributes
        src_type = edge.src_id.split(':')[0] if ':' in edge.src_id else 'unknown'
        dst_type = edge.dst_id.split(':')[0] if ':' in edge.dst_id else 'unknown'
        key = self._edge_key(src_type, edge.src_id, edge.edge_type, dst_type, edge.dst_id)
        obj = {
            "timestamp": edge.timestamp,
            "features": edge.features.tolist() if edge.features is not None else None,
            "vector_clock": edge.vector_clock.to_json() if edge.vector_clock else None,
            "deleted": edge.deleted,
        }
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self.executor, self.db.put, key, pickle.dumps(obj))

    async def delete_edge(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str) -> None:
        """Delete an edge from RocksDB."""
        key = self._edge_key(src_type, src_id, edge_type, dst_type, dst_id)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self.executor, self.db.delete, key)

    async def get_neighbors(
        self,
        node_type: str,
        node_id: str,
        edge_types: Optional[List[str]] = None,
        limit: int = 1000
    ) -> List[NeighborEntry]:
        loop = asyncio.get_event_loop()
        key = self._adj_key(node_type, node_id)
        data = await loop.run_in_executor(self.executor, self.db.get, key)
        if data is None:
            return []
        obj = pickle.loads(data)
        neighbors = []
        for entry in obj:
            if len(entry) == 4:
                n_type, n_id, e_type, ts = entry
                features = None
            else:
                n_type, n_id, e_type, ts, features = entry
            deg = await self.get_node_degree(n_type, n_id)
            neighbors.append(NeighborEntry(
                neighbor_id=n_id,
                neighbor_type=n_type,
                edge_type=e_type,
                edge_timestamp=ts,
                edge_features=np.array(features) if features else None,
                neighbor_degree=deg,
            ))
        if edge_types:
            neighbors = [n for n in neighbors if n.edge_type in edge_types]
        if limit and len(neighbors) > limit:
            neighbors = neighbors[:limit]
        return neighbors

    async def get_node_degree(self, node_type: str, node_id: str) -> int:
        node = await self.get_node(node_type, node_id)
        if node:
            return node.degree
        neighbors = await self.get_neighbors(node_type, node_id, limit=10000)
        return len(neighbors)

    async def close(self):
        self.executor.shutdown(wait=True)

# ------------------------------------------------------------------------------
# Cold Tier: S3 (archival, long‑term storage)
# ------------------------------------------------------------------------------

class ColdTierStorage(GraphStorage):
    """S3‑based cold storage for infrequently accessed data."""

    def __init__(
        self,
        bucket: str,
        prefix: str = "graph/",
        s3_client=None,
        partitioner: Optional[GraphPartitioner] = None,
    ):
        if not S3_AVAILABLE:
            raise RuntimeError("boto3 not installed")
        self.bucket = bucket
        self.prefix = prefix.rstrip('/') + '/'
        self.s3 = s3_client or boto3.client('s3')
        self.partitioner = partitioner or get_default_partitioner()

    def _node_key(self, node_type: str, node_id: str) -> str:
        shard = self.partitioner.get_shard(node_type, node_id)
        return f"{self.prefix}shard={shard}/{node_type}/{node_id}.parquet"

    def _edge_key(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str) -> str:
        # Use source node's shard
        shard = self.partitioner.get_shard(src_type, src_id)
        return f"{self.prefix}shard={shard}/edges/{src_type}:{src_id}:{edge_type}:{dst_type}:{dst_id}.parquet"

    async def get_node(self, node_type: str, node_id: str) -> Optional[NodeData]:
        key = self._node_key(node_type, node_id)
        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.s3.get_object(Bucket=self.bucket, Key=key)
            )
            body = response['Body'].read()
            if not PYARROW_AVAILABLE:
                raise RuntimeError("pyarrow required for cold tier")
            reader = pa_ipc.open_stream(body)
            table = reader.read_all()
            row = table.to_pylist()[0]
            return NodeData(
                node_id=node_id,
                node_type=node_type,
                features=np.array(row['features']),
                timestamp=row['timestamp'],
                degree=row.get('degree', 0),
                vector_clock=VectorClock.from_json(row['vector_clock']) if row.get('vector_clock') else None,
            )
        except botocore.exceptions.ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                return None
            raise
        except Exception as e:
            graph_storage_errors.labels(operation="get_node", tier="cold").inc()
            logger.error(f"S3 get_node error: {e}")
            raise

    async def put_node(self, node: NodeData) -> None:
        key = self._node_key(node.node_type, node.node_id)
        if not PYARROW_AVAILABLE:
            raise RuntimeError("pyarrow required for cold tier")
        data = [{
            'node_id': node.node_id,
            'node_type': node.node_type,
            'features': node.features.tolist(),
            'timestamp': node.timestamp,
            'degree': node.degree,
            'vector_clock': node.vector_clock.to_json() if node.vector_clock else None,
        }]
        table = pa.Table.from_pylist(data)
        sink = pa.BufferOutputStream()
        writer = pa_ipc.new_stream(sink, table.schema)
        writer.write_table(table)
        writer.close()
        buffer = sink.getvalue()
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: self.s3.put_object(Bucket=self.bucket, Key=key, Body=buffer.to_pybytes())
        )

    async def delete_node(self, node_type: str, node_id: str) -> None:
        """Delete a node from S3."""
        key = self._node_key(node_type, node_id)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: self.s3.delete_object(Bucket=self.bucket, Key=key)
        )

    async def get_edge(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str) -> Optional[EdgeData]:
        key = self._edge_key(src_type, src_id, edge_type, dst_type, dst_id)
        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.s3.get_object(Bucket=self.bucket, Key=key)
            )
            body = response['Body'].read()
            if not PYARROW_AVAILABLE:
                raise RuntimeError("pyarrow required for cold tier")
            reader = pa_ipc.open_stream(body)
            table = reader.read_all()
            row = table.to_pylist()[0]
            return EdgeData(
                src_id=src_id,
                dst_id=dst_id,
                edge_type=edge_type,
                timestamp=row['timestamp'],
                features=np.array(row['features']) if row.get('features') else None,
                vector_clock=VectorClock.from_json(row['vector_clock']) if row.get('vector_clock') else None,
            )
        except botocore.exceptions.ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                return None
            raise
        except Exception as e:
            graph_storage_errors.labels(operation="get_edge", tier="cold").inc()
            logger.error(f"S3 get_edge error: {e}")
            raise

    async def put_edge(self, edge: EdgeData) -> None:
        src_type = edge.src_id.split(':')[0] if ':' in edge.src_id else 'unknown'
        dst_type = edge.dst_id.split(':')[0] if ':' in edge.dst_id else 'unknown'
        key = self._edge_key(src_type, edge.src_id, edge.edge_type, dst_type, edge.dst_id)
        if not PYARROW_AVAILABLE:
            raise RuntimeError("pyarrow required for cold tier")
        data = [{
            'src_id': edge.src_id,
            'dst_id': edge.dst_id,
            'edge_type': edge.edge_type,
            'timestamp': edge.timestamp,
            'features': edge.features.tolist() if edge.features is not None else None,
            'vector_clock': edge.vector_clock.to_json() if edge.vector_clock else None,
        }]
        table = pa.Table.from_pylist(data)
        sink = pa.BufferOutputStream()
        writer = pa_ipc.new_stream(sink, table.schema)
        writer.write_table(table)
        writer.close()
        buffer = sink.getvalue()
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: self.s3.put_object(Bucket=self.bucket, Key=key, Body=buffer.to_pybytes())
        )

    async def delete_edge(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str) -> None:
        """Delete an edge from S3."""
        key = self._edge_key(src_type, src_id, edge_type, dst_type, dst_id)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: self.s3.delete_object(Bucket=self.bucket, Key=key)
        )

    async def get_neighbors(
        self,
        node_type: str,
        node_id: str,
        edge_types: Optional[List[str]] = None,
        limit: int = 1000
    ) -> List[NeighborEntry]:
        # In cold tier, we might not have adjacency lists; we could scan edges.
        # For simplicity, return empty; cold tier is for long-term archival, not real-time queries.
        return []

    async def get_node_degree(self, node_type: str, node_id: str) -> int:
        # Not applicable for cold tier
        return 0

    async def close(self):
        pass

# ------------------------------------------------------------------------------
# MultiTierGraph: coordinator across hot, warm, cold
# ------------------------------------------------------------------------------

class MultiTierGraph:
    """
    Coordinates graph operations across hot, warm, and cold storage tiers.

    Implements:
      - Write-through: writes go to hot tier, asynchronously to warm/cold.
      - Read: try hot, then warm, then cold (with fallback).
      - Conflict resolution using vector clocks.
      - Partitioning to colocate data.
    """

    def __init__(
        self,
        hot: HotTierStorage,
        warm: WarmTierStorage,
        cold: ColdTierStorage,
        partitioner: GraphPartitioner,
        conflict_resolver: Optional[ConflictResolver] = None,
    ):
        self.hot = hot
        self.warm = warm
        self.cold = cold
        self.partitioner = partitioner
        self.conflict_resolver = conflict_resolver or ConflictResolver()
        self._write_queue = asyncio.Queue()  # for async warm/cold writes
        self._worker_task: Optional[asyncio.Task] = None

    async def start(self):
        """Start background worker for async writes."""
        self._worker_task = asyncio.create_task(self._write_worker())

    async def stop(self):
        """Stop background worker and drain queue."""
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

    async def _write_worker(self):
        """Background task that processes the write queue to warm/cold tiers."""
        while True:
            try:
                op = await self._write_queue.get()
                tier = op['tier']  # 'warm' or 'cold'
                func = op['func']   # 'put_node' or 'put_edge'
                args = op['args']
                kwargs = op['kwargs']
                if tier == 'warm':
                    await getattr(self.warm, func)(*args, **kwargs)
                elif tier == 'cold':
                    await getattr(self.cold, func)(*args, **kwargs)
                self._write_queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Write worker error: {e}")

    # --------------------------------------------------------------------------
    # Node operations
    # --------------------------------------------------------------------------

    async def get_node(self, node_type: str, node_id: str) -> Optional[NodeData]:
        """Get node from hot, fallback to warm, then cold."""
        with trace_span("get_node", {"node_type": node_type, "node_id": node_id}):
            # Hot
            node = await self.hot.get_node(node_type, node_id)
            if node is not None:
                return node
            # Warm
            node = await self.warm.get_node(node_type, node_id)
            if node is not None:
                # Optionally promote to hot (if recently accessed)
                await self.hot.put_node(node)
                return node
            # Cold
            node = await self.cold.get_node(node_type, node_id)
            if node is not None:
                await self.hot.put_node(node)
                return node
            return None

    async def put_node(self, node: NodeData, region: str, timestamp: Optional[float] = None) -> None:
        """Write node with vector clock resolution."""
        with trace_span("put_node", {"node_type": node.node_type, "node_id": node.node_id}):
            # Fetch existing node for conflict resolution
            existing = await self.get_node(node.node_type, node.node_id)
            existing_clock = existing.vector_clock if existing else None
            incoming_clock = node.vector_clock or VectorClock().increment(region, timestamp)
            # Resolve
            resolved_data, resolved_clock = self.conflict_resolver.resolve_node(
                f"{node.node_type}:{node.node_id}",
                existing.__dict__ if existing else None,
                {
                    "features": node.features.tolist(),
                    "timestamp": node.timestamp,
                    "degree": node.degree,
                    "deleted": node.deleted,
                },
                existing_clock,
                incoming_clock
            )
            # Convert back to NodeData
            resolved_node = NodeData(
                node_id=node.node_id,
                node_type=node.node_type,
                features=np.array(resolved_data["features"]),
                timestamp=resolved_data["timestamp"],
                degree=resolved_data["degree"],
                vector_clock=resolved_clock,
                deleted=resolved_data["deleted"],
            )
            # Write to hot
            await self.hot.put_node(resolved_node)
            # Queue for warm and cold
            await self._write_queue.put({
                'tier': 'warm',
                'func': 'put_node',
                'args': (resolved_node,),
                'kwargs': {}
            })
            await self._write_queue.put({
                'tier': 'cold',
                'func': 'put_node',
                'args': (resolved_node,),
                'kwargs': {}
            })

    async def delete_node(self, node_type: str, node_id: str, region: str) -> None:
        """Mark node as deleted (tombstone)."""
        node = await self.get_node(node_type, node_id)
        if node:
            node.deleted = True
            node.vector_clock = node.vector_clock or VectorClock()
            node.vector_clock.increment(region)
            await self.put_node(node, region)

    # --------------------------------------------------------------------------
    # Edge operations
    # --------------------------------------------------------------------------

    async def get_edge(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str) -> Optional[EdgeData]:
        """Get edge from hot, fallback to warm, then cold."""
        edge = await self.hot.get_edge(src_type, src_id, edge_type, dst_type, dst_id)
        if edge is not None:
            return edge
        edge = await self.warm.get_edge(src_type, src_id, edge_type, dst_type, dst_id)
        if edge is not None:
            await self.hot.put_edge(edge)
            return edge
        edge = await self.cold.get_edge(src_type, src_id, edge_type, dst_type, dst_id)
        if edge is not None:
            await self.hot.put_edge(edge)
        return edge

    async def put_edge(self, edge: EdgeData, region: str, timestamp: Optional[float] = None) -> None:
        """Write edge with conflict resolution."""
        with trace_span("put_edge", {"edge": f"{edge.src_id}->{edge.dst_id}"}):
            existing = await self.get_edge(
                edge.src_id.split(':')[0], edge.src_id,
                edge.edge_type,
                edge.dst_id.split(':')[0], edge.dst_id
            )
            existing_clock = existing.vector_clock if existing else None
            incoming_clock = edge.vector_clock or VectorClock().increment(region, timestamp)
            resolved_data, resolved_clock = self.conflict_resolver.resolve_edge(
                (edge.src_id.split(':')[0], edge.edge_type, edge.dst_id.split(':')[0]),
                existing.__dict__ if existing else None,
                {
                    "timestamp": edge.timestamp,
                    "features": edge.features.tolist() if edge.features is not None else None,
                    "deleted": edge.deleted,
                },
                existing_clock,
                incoming_clock
            )
            resolved_edge = EdgeData(
                src_id=edge.src_id,
                dst_id=edge.dst_id,
                edge_type=edge.edge_type,
                timestamp=resolved_data["timestamp"],
                features=np.array(resolved_data["features"]) if resolved_data.get("features") else None,
                vector_clock=resolved_clock,
                deleted=resolved_data.get("deleted", False),
            )
            await self.hot.put_edge(resolved_edge)
            await self._write_queue.put({
                'tier': 'warm',
                'func': 'put_edge',
                'args': (resolved_edge,),
                'kwargs': {}
            })
            await self._write_queue.put({
                'tier': 'cold',
                'func': 'put_edge',
                'args': (resolved_edge,),
                'kwargs': {}
            })

    async def delete_edge(self, src_type: str, src_id: str, edge_type: str, dst_type: str, dst_id: str, region: str) -> None:
        """Mark edge as deleted (tombstone)."""
        edge = await self.get_edge(src_type, src_id, edge_type, dst_type, dst_id)
        if edge:
            edge.deleted = True
            edge.vector_clock = edge.vector_clock or VectorClock()
            edge.vector_clock.increment(region)
            await self.put_edge(edge, region)

    # --------------------------------------------------------------------------
    # Neighbor queries
    # --------------------------------------------------------------------------

    async def get_neighbors(
        self,
        node_type: str,
        node_id: str,
        edge_types: Optional[List[str]] = None,
        limit: int = 1000,
    ) -> List[NeighborEntry]:
        """Get neighbors primarily from hot tier, fallback to warm."""
        with trace_span("get_neighbors", {"node_type": node_type, "node_id": node_id}):
            # Try hot first
            neighbors = await self.hot.get_neighbors(node_type, node_id, edge_types, limit)
            if neighbors:
                return neighbors
            # Try warm
            neighbors = await self.warm.get_neighbors(node_type, node_id, edge_types, limit)
            if neighbors:
                # Optionally promote adjacency list to hot
                # We would need to store it in hot's adjacency key
                pass
            return neighbors

    async def get_node_degree(self, node_type: str, node_id: str) -> int:
        node = await self.get_node(node_type, node_id)
        if node:
            return node.degree
        neighbors = await self.get_neighbors(node_type, node_id, limit=10000)
        return len(neighbors)

# ------------------------------------------------------------------------------
# Factory to create storage from config
# ------------------------------------------------------------------------------

async def create_storage_from_config(config: dict) -> MultiTierGraph:
    """Create a fully initialized MultiTierGraph from a configuration dictionary."""
    partitioner = get_default_partitioner(config.get("graph_shards", 64))

    # Redis hot tier
    redis_config = config.get("redis", {})
    redis_client = redis.Redis(
        host=redis_config.get("host", "localhost"),
        port=redis_config.get("port", 6379),
        db=redis_config.get("db", 0),
        password=redis_config.get("password"),
        decode_responses=False,
    )
    hot = HotTierStorage(redis_client, partitioner, ttl_seconds=redis_config.get("ttl", 86400))

    # RocksDB warm tier
    warm_path = config.get("warm_db_path", "/data/warm_graph")
    warm = WarmTierStorage(warm_path, partitioner)

    # S3 cold tier
    s3_config = config.get("s3", {})
    cold = ColdTierStorage(
        bucket=s3_config.get("bucket", "fraud-ring-graph"),
        prefix=s3_config.get("prefix", "graph/"),
        partitioner=partitioner,
    )

    multi = MultiTierGraph(hot, warm, cold, partitioner)
    await multi.start()
    return multi

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------