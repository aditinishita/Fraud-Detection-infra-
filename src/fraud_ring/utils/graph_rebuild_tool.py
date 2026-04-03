# utils/graph_rebuild_tool.py
# v7 — Tool for rebuilding graph state from compacted archival Kafka topic

import asyncio
import time
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.graph.write_coordinator import GraphWriteCoordinator
from fraud_ring.graph.storage import MultiTierGraph
from fraud_ring.sre.tracing import trace_span, get_tracer
from fraud_ring.utils.structured_logger import StructuredLogger

logger = StructuredLogger(__name__)
tracer = get_tracer(__name__)

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

@dataclass
class GraphRebuildConfig:
    """Configuration for graph rebuild tool."""
    # Kafka consumer settings
    bootstrap_servers: str = "localhost:9092"
    compacted_topic: str = "graph_state_compacted"
    consumer_group: str = "graph-rebuild-tool"
    # Target tier to rebuild
    target_tier: str = "hot"          # "hot", "warm", "cold"
    # Batch size for writes
    batch_size: int = 1000
    # Whether to verify after rebuild
    verify: bool = True
    # Maximum time to wait for rebuild (seconds)
    timeout_seconds: int = 300

# ------------------------------------------------------------------------------
# GraphRebuildTool
# ------------------------------------------------------------------------------

class GraphRebuildTool:
    """
    Tool to rebuild graph state from the compacted Kafka topic `graph_state_compacted`.

    This topic contains the latest feature vector per entity (log‑compacted),
    enabling fast disaster recovery without replaying the entire event stream.

    The tool:
        - Consumes all messages from the compacted topic.
        - For each entity, writes the latest state to the target graph tier.
        - Optionally verifies that all entities were written correctly.
    """

    def __init__(
        self,
        graph_coordinator: GraphWriteCoordinator,
        config: Optional[GraphRebuildConfig] = None,
    ):
        self.graph = graph_coordinator
        self.config = config or GraphRebuildConfig()
        self._consumer = None
        self._processed_count = 0
        self._error_count = 0

    async def rebuild(self) -> Dict[str, Any]:
        """
        Execute the rebuild process.

        Returns:
            Dictionary with statistics: processed, errors, duration_seconds.
        """
        start_time = time.time()

        try:
            # Create Kafka consumer
            self._consumer = self._create_consumer()
            self._consumer.subscribe([self.config.compacted_topic])

            logger.info(f"Starting graph rebuild from {self.config.compacted_topic} "
                        f"to {self.config.target_tier} tier")

            await self._consume_and_write()

            # Optionally verify
            if self.config.verify:
                await self._verify_rebuild()

            duration = time.time() - start_time
            logger.info(f"Graph rebuild completed in {duration:.2f}s: "
                        f"processed={self._processed_count}, errors={self._error_count}")

            return {
                "processed": self._processed_count,
                "errors": self._error_count,
                "duration_seconds": duration,
                "target_tier": self.config.target_tier,
            }

        except Exception as e:
            logger.error(f"Graph rebuild failed: {e}", exc_info=True)
            raise
        finally:
            if self._consumer:
                self._consumer.close()

    def _create_consumer(self):
        """Create Kafka consumer for the compacted topic."""
        from confluent_kafka import Consumer, KafkaError, KafkaException
        conf = {
            'bootstrap.servers': self.config.bootstrap_servers,
            'group.id': self.config.consumer_group,
            'auto.offset.reset': 'earliest',
            'enable.auto.commit': False,
            'max.poll.records': self.config.batch_size,
        }
        return Consumer(conf)

    async def _consume_and_write(self):
        """
        Consume all messages from the compacted topic and write to graph.
        """
        import json
        from fraud_ring.graph.storage import NodeData
        import numpy as np

        while True:
            # Poll with timeout
            msg = self._consumer.poll(1.0)
            if msg is None:
                # No message; check if we've reached end
                # We'll stop when we've exhausted the topic (no new messages after some idle time)
                # For simplicity, we'll break after 5 consecutive empty polls
                if hasattr(self, '_empty_polls'):
                    self._empty_polls += 1
                    if self._empty_polls > 5:
                        break
                else:
                    self._empty_polls = 1
                continue
            else:
                self._empty_polls = 0

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                else:
                    logger.error(f"Kafka error: {msg.error()}")
                    continue

            # Deserialize message
            try:
                value = json.loads(msg.value().decode('utf-8'))
                key = msg.key().decode('utf-8') if msg.key() else None
                if not key:
                    logger.warning("Message without key, skipping")
                    continue

                # Parse key: format "node_type:node_id"
                parts = key.split(':', 1)
                if len(parts) != 2:
                    logger.warning(f"Invalid key format: {key}")
                    continue
                node_type, node_id = parts

                # Extract features
                features = np.array(value.get('features', []), dtype=np.float32)
                timestamp = value.get('timestamp', time.time())
                degree = value.get('degree', 0)
                vector_clock = value.get('vector_clock')
                deleted = value.get('deleted', False)

                # Create NodeData
                from fraud_ring.graph.conflict_resolver import VectorClock
                node = NodeData(
                    node_id=node_id,
                    node_type=node_type,
                    features=features,
                    timestamp=timestamp,
                    degree=degree,
                    vector_clock=VectorClock.from_json(vector_clock) if vector_clock else None,
                    deleted=deleted,
                )

                # Write to graph (depending on target tier, we may write to different storage)
                if self.config.target_tier == "hot":
                    await self.graph.graph.hot.put_node(node)
                elif self.config.target_tier == "warm":
                    await self.graph.graph.warm.put_node(node)
                elif self.config.target_tier == "cold":
                    await self.graph.graph.cold.put_node(node)
                else:
                    # Write to all tiers (default)
                    await self.graph.graph.put_node(node, "rebuild", timestamp)

                self._processed_count += 1
                if self._processed_count % 10000 == 0:
                    logger.info(f"Processed {self._processed_count} entities")

            except Exception as e:
                logger.error(f"Failed to process message: {e}")
                self._error_count += 1

        # Commit offsets after processing
        self._consumer.commit(asynchronous=False)
        logger.info("Finished consuming compacted topic")

    async def _verify_rebuild(self):
        """
        Verify that rebuild was successful by checking a sample of entities.
        This is a placeholder; actual verification would compare counts
        or check a random sample.
        """
        logger.info("Verifying rebuild (sampling not implemented)")
        # In production, we might check that the total number of entities matches
        # some expected count from the compacted topic, or run a few sample queries.
        pass


# ------------------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------------------

async def main():
    """Run the rebuild tool from command line."""
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Rebuild graph from compacted topic")
    parser.add_argument("--bootstrap-servers", default=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"))
    parser.add_argument("--topic", default=os.environ.get("COMPACTED_TOPIC", "graph_state_compacted"))
    parser.add_argument("--target-tier", default="hot", choices=["hot", "warm", "cold", "all"])
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    # Create graph coordinator and storage (needs to be initialized)
    # This is a simplified example; in production, we'd have a proper initialization.
    from fraud_ring.graph.storage import create_storage_from_config
    from fraud_ring.graph.write_coordinator import GraphWriteCoordinator
    from fraud_ring.features.computers import FeatureComputer

    config = {
        "graph_shards": 64,
        "redis": {"host": "localhost", "port": 6379, "db": 0},
        "warm_db_path": "/data/warm_graph",
        "s3": {"bucket": "fraud-ring-graph", "prefix": "graph/"},
    }
    graph_storage = await create_storage_from_config(config)
    # For rebuild, we might not need full feature computer
    # We'll create a minimal coordinator
    coordinator = GraphWriteCoordinator(graph_storage, feature_computer=None)  # type: ignore

    rebuild_config = GraphRebuildConfig(
        bootstrap_servers=args.bootstrap_servers,
        compacted_topic=args.topic,
        target_tier=args.target_tier,
        batch_size=args.batch_size,
        verify=args.verify,
    )
    tool = GraphRebuildTool(coordinator, rebuild_config)
    result = await tool.rebuild()
    print(f"Rebuild complete: {result}")

if __name__ == "__main__":
    asyncio.run(main())

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------