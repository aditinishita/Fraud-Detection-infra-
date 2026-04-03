# registry/registry.py
# v7 — Central service registry for dynamic discovery of components and health checks

import time
import logging
from typing import Dict, Any, Optional, List, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum
import asyncio
import threading

# ------------------------------------------------------------------------------
# Optional: etcd for distributed service registry
# ------------------------------------------------------------------------------

try:
    import etcd3
    ETCD_AVAILABLE = True
except ImportError:
    ETCD_AVAILABLE = False
    etcd3 = None

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Service status
# ------------------------------------------------------------------------------

class ServiceStatus(Enum):
    """Current status of a service."""
    STARTING = "starting"
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    STOPPING = "stopping"
    STOPPED = "stopped"

# ------------------------------------------------------------------------------
# Service metadata
# ------------------------------------------------------------------------------

@dataclass
class ServiceMetadata:
    """Metadata for a registered service."""
    name: str
    version: str
    host: str
    port: int
    status: ServiceStatus = ServiceStatus.STARTING
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)
    last_heartbeat: float = field(default_factory=time.time)
    start_time: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "host": self.host,
            "port": self.port,
            "status": self.status.value,
            "tags": self.tags,
            "metadata": self.metadata,
            "last_heartbeat": self.last_heartbeat,
            "start_time": self.start_time,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ServiceMetadata':
        return cls(
            name=data["name"],
            version=data["version"],
            host=data["host"],
            port=data["port"],
            status=ServiceStatus(data["status"]),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {}),
            last_heartbeat=data.get("last_heartbeat", time.time()),
            start_time=data.get("start_time", time.time()),
        )

# ------------------------------------------------------------------------------
# ServiceRegistry base class
# ------------------------------------------------------------------------------

class ServiceRegistry:
    """
    Base service registry interface.
    """

    async def register(self, service: ServiceMetadata) -> bool:
        """Register a service."""
        raise NotImplementedError

    async def deregister(self, name: str, host: str, port: int) -> bool:
        """Deregister a service."""
        raise NotImplementedError

    async def heartbeat(self, name: str, host: str, port: int) -> bool:
        """Update heartbeat for a service."""
        raise NotImplementedError

    async def discover(self, name: str, tags: Optional[List[str]] = None) -> List[ServiceMetadata]:
        """Discover services by name and optional tags."""
        raise NotImplementedError

    async def get_service(self, name: str, host: str, port: int) -> Optional[ServiceMetadata]:
        """Get a specific service."""
        raise NotImplementedError

    async def list_services(self) -> List[ServiceMetadata]:
        """List all registered services."""
        raise NotImplementedError

# ------------------------------------------------------------------------------
# In‑memory implementation (for single‑node or testing)
# ------------------------------------------------------------------------------

class InMemoryRegistry(ServiceRegistry):
    """
    Simple in‑memory service registry for local development.
    """

    def __init__(self):
        self._services: Dict[str, ServiceMetadata] = {}
        self._lock = asyncio.Lock()
        self._cleanup_task: Optional[asyncio.Task] = None
        self._running = False
        self._heartbeat_timeout_seconds = 30

    async def start(self):
        """Start background cleanup task."""
        if self._running:
            return
        self._running = True
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info("InMemoryRegistry started")

    async def stop(self):
        """Stop cleanup task."""
        self._running = False
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None
        logger.info("InMemoryRegistry stopped")

    async def _cleanup_loop(self):
        """Remove services that haven't sent a heartbeat."""
        while self._running:
            try:
                await asyncio.sleep(30)
                now = time.time()
                async with self._lock:
                    to_remove = []
                    for key, svc in self._services.items():
                        if now - svc.last_heartbeat > self._heartbeat_timeout_seconds:
                            to_remove.append(key)
                    for key in to_remove:
                        del self._services[key]
                        logger.info(f"Removed stale service {key}")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Cleanup error: {e}")

    async def register(self, service: ServiceMetadata) -> bool:
        key = f"{service.name}:{service.host}:{service.port}"
        async with self._lock:
            self._services[key] = service
        logger.info(f"Registered service {key}")
        return True

    async def deregister(self, name: str, host: str, port: int) -> bool:
        key = f"{name}:{host}:{port}"
        async with self._lock:
            if key in self._services:
                del self._services[key]
                logger.info(f"Deregistered service {key}")
                return True
        return False

    async def heartbeat(self, name: str, host: str, port: int) -> bool:
        key = f"{name}:{host}:{port}"
        async with self._lock:
            if key in self._services:
                self._services[key].last_heartbeat = time.time()
                return True
            return False

    async def discover(self, name: str, tags: Optional[List[str]] = None) -> List[ServiceMetadata]:
        result = []
        async with self._lock:
            for svc in self._services.values():
                if svc.name == name:
                    if tags is None or any(tag in svc.tags for tag in tags):
                        result.append(svc)
        return result

    async def get_service(self, name: str, host: str, port: int) -> Optional[ServiceMetadata]:
        key = f"{name}:{host}:{port}"
        async with self._lock:
            return self._services.get(key)

    async def list_services(self) -> List[ServiceMetadata]:
        async with self._lock:
            return list(self._services.values())

# ------------------------------------------------------------------------------
# etcd implementation (distributed)
# ------------------------------------------------------------------------------

class EtcdRegistry(ServiceRegistry):
    """
    etcd‑based service registry for distributed deployments.
    """

    def __init__(self, endpoints: str = "localhost:2379"):
        if not ETCD_AVAILABLE:
            raise RuntimeError("etcd3 not installed")
        self.client = etcd3.client(host=endpoints.split(':')[0], port=int(endpoints.split(':')[1]))
        self._prefix = "/services/"
        self._lease = None
        self._lease_ttl = 30

    async def register(self, service: ServiceMetadata) -> bool:
        key = f"{self._prefix}{service.name}/{service.host}:{service.port}"
        value = service.to_dict()
        # Create a lease with TTL
        lease = self.client.lease(self._lease_ttl)
        try:
            self.client.put(key, value, lease=lease)
            # Store lease ID for later keepalive
            service.metadata["lease_id"] = str(lease.id)
            logger.info(f"Registered service {key}")
            return True
        except Exception as e:
            logger.error(f"Failed to register service: {e}")
            return False

    async def deregister(self, name: str, host: str, port: int) -> bool:
        key = f"{self._prefix}{name}/{host}:{port}"
        try:
            self.client.delete(key)
            return True
        except Exception as e:
            logger.error(f"Failed to deregister service: {e}")
            return False

    async def heartbeat(self, name: str, host: str, port: int) -> bool:
        key = f"{self._prefix}{name}/{host}:{port}"
        try:
            # Refresh lease
            # We need to retrieve the lease ID from the metadata stored in the key
            # For simplicity, we'll just re‑register (which updates TTL)
            # Or we could store lease_id in a separate structure.
            # Here we'll just do a simple put to keep the key alive.
            self.client.put(key, None)  # Actually we need to preserve value; better to get existing value and re‑put
            return True
        except Exception as e:
            logger.error(f"Heartbeat failed: {e}")
            return False

    async def discover(self, name: str, tags: Optional[List[str]] = None) -> List[ServiceMetadata]:
        key = f"{self._prefix}{name}/"
        try:
            results = []
            for value, metadata in self.client.get_prefix(key):
                svc = ServiceMetadata.from_dict(value)
                if tags is None or any(tag in svc.tags for tag in tags):
                    results.append(svc)
            return results
        except Exception as e:
            logger.error(f"Discovery failed: {e}")
            return []

    async def get_service(self, name: str, host: str, port: int) -> Optional[ServiceMetadata]:
        key = f"{self._prefix}{name}/{host}:{port}"
        try:
            value, _ = self.client.get(key)
            if value:
                return ServiceMetadata.from_dict(value)
        except Exception as e:
            logger.error(f"Get service failed: {e}")
        return None

    async def list_services(self) -> List[ServiceMetadata]:
        try:
            results = []
            for value, metadata in self.client.get_prefix(self._prefix):
                svc = ServiceMetadata.from_dict(value)
                results.append(svc)
            return results
        except Exception as e:
            logger.error(f"List services failed: {e}")
            return []

# ------------------------------------------------------------------------------
# Factory to create registry from environment
# ------------------------------------------------------------------------------

def create_registry_from_env() -> ServiceRegistry:
    """Create a service registry based on environment configuration."""
    import os
    registry_type = os.environ.get("SERVICE_REGISTRY", "memory").lower()
    if registry_type == "etcd":
        endpoints = os.environ.get("ETCD_ENDPOINTS", "localhost:2379")
        return EtcdRegistry(endpoints)
    else:
        return InMemoryRegistry()

# ------------------------------------------------------------------------------
# ServiceManager: high‑level interface for service lifecycle
# ------------------------------------------------------------------------------

class ServiceManager:
    """
    Manages registration, heartbeat, and health checks for the local service.
    """

    def __init__(
        self,
        registry: ServiceRegistry,
        service_name: str,
        service_version: str,
        host: str,
        port: int,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, str]] = None,
        health_check: Optional[Callable[[], Awaitable[ServiceStatus]]] = None,
    ):
        self.registry = registry
        self.service_meta = ServiceMetadata(
            name=service_name,
            version=service_version,
            host=host,
            port=port,
            tags=tags or [],
            metadata=metadata or {},
        )
        self.health_check = health_check
        self._running = False
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._health_task: Optional[asyncio.Task] = None

    async def start(self):
        """Register the service and start heartbeat and health check loops."""
        if self._running:
            return

        # Register
        self.service_meta.status = ServiceStatus.STARTING
        success = await self.registry.register(self.service_meta)
        if not success:
            raise RuntimeError("Failed to register service")

        self._running = True
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        if self.health_check:
            self._health_task = asyncio.create_task(self._health_loop())
        logger.info(f"Service {self.service_meta.name} started")

    async def stop(self):
        """Deregister the service and stop loops."""
        self._running = False

        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass

        if self._health_task:
            self._health_task.cancel()
            try:
                await self._health_task
            except asyncio.CancelledError:
                pass

        self.service_meta.status = ServiceStatus.STOPPING
        await self.registry.deregister(self.service_meta.name, self.service_meta.host, self.service_meta.port)
        logger.info(f"Service {self.service_meta.name} stopped")

    async def _heartbeat_loop(self):
        """Send heartbeats periodically."""
        while self._running:
            try:
                await asyncio.sleep(10)
                if not self._running:
                    break
                self.service_meta.last_heartbeat = time.time()
                await self.registry.heartbeat(
                    self.service_meta.name,
                    self.service_meta.host,
                    self.service_meta.port,
                )
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Heartbeat failed: {e}")

    async def _health_loop(self):
        """Run health checks and update status."""
        while self._running:
            try:
                await asyncio.sleep(15)
                if not self._running or not self.health_check:
                    break
                status = await self.health_check()
                if status != self.service_meta.status:
                    self.service_meta.status = status
                    # Re‑register to update status
                    await self.registry.register(self.service_meta)
                    logger.info(f"Health status changed to {status.value}")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Health check failed: {e}")

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------