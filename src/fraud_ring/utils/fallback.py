# utils/fallback.py
# v7 — Fallback mechanisms for degraded operations and graceful error handling

import functools
import time
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional, TypeVar, Union, Awaitable
import asyncio

# ------------------------------------------------------------------------------
# Optional metrics integration (safe import)
# ------------------------------------------------------------------------------

try:
    from fraud_ring.sre.metrics import fallback_triggered, fallback_success, fallback_failure
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False
    # Define dummy metrics if not available
    def fallback_triggered(*args, **kwargs): pass
    def fallback_success(*args, **kwargs): pass
    def fallback_failure(*args, **kwargs): pass

# ------------------------------------------------------------------------------
# Structured logger (assumed available)
# ------------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Types
# ------------------------------------------------------------------------------

T = TypeVar('T')
FallbackFunc = Callable[..., Union[T, Awaitable[T]]]

# ------------------------------------------------------------------------------
# Fallback result
# ------------------------------------------------------------------------------

@dataclass
class FallbackResult:
    """Result of a fallback execution."""
    success: bool
    value: Any = None
    error: Optional[Exception] = None
    fallback_name: str = ""
    duration_ms: float = 0.0
    from_cache: bool = False

# ------------------------------------------------------------------------------
# Fallback strategy enumeration
# ------------------------------------------------------------------------------

class FallbackStrategy(Enum):
    """Strategy to use when primary operation fails."""
    RETURN_NONE = "return_none"                # Return None (or default)
    RETURN_CACHED = "return_cached"             # Return last known good value
    EXECUTE_FALLBACK_FUNC = "execute_fallback"  # Execute a fallback function
    RAISE = "raise"                             # Re-raise the exception
    CIRCUIT_BREAKER = "circuit_breaker"          # Use circuit breaker state

# ------------------------------------------------------------------------------
# Fallback configuration
# ------------------------------------------------------------------------------

@dataclass
class FallbackConfig:
    """Configuration for a fallback handler."""
    strategy: FallbackStrategy = FallbackStrategy.RETURN_NONE
    fallback_func: Optional[FallbackFunc] = None
    default_value: Any = None
    cache_ttl_seconds: float = 60.0
    max_cache_size: int = 1000
    metrics_prefix: str = "fallback"
    log_failures: bool = True
    raise_on_cache_miss: bool = False

# ------------------------------------------------------------------------------
# Simple cache for fallback values
# ------------------------------------------------------------------------------

class FallbackCache:
    """Simple time-based cache for fallback values."""

    def __init__(self, max_size: int = 1000, default_ttl: float = 60.0):
        self._cache: Dict[str, tuple] = {}  # key -> (value, expiry)
        self.max_size = max_size
        self.default_ttl = default_ttl

    def get(self, key: str) -> Optional[Any]:
        """Return cached value if exists and not expired."""
        if key not in self._cache:
            return None
        value, expiry = self._cache[key]
        if expiry < time.time():
            del self._cache[key]
            return None
        return value

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Store value with TTL."""
        if len(self._cache) >= self.max_size:
            # Simple eviction: remove oldest (could be improved)
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
            del self._cache[oldest_key]
        expiry = time.time() + (ttl if ttl is not None else self.default_ttl)
        self._cache[key] = (value, expiry)

    def clear(self) -> None:
        self._cache.clear()

# ------------------------------------------------------------------------------
# Main fallback handler
# ------------------------------------------------------------------------------

class FallbackHandler:
    """
    Handles fallback logic for operations that may fail.

    Can be used as a decorator or instantiated directly.
    """

    def __init__(
        self,
        name: str,
        config: Optional[FallbackConfig] = None,
        cache: Optional[FallbackCache] = None,
    ):
        self.name = name
        self.config = config or FallbackConfig()
        self.cache = cache or FallbackCache(
            max_size=self.config.max_cache_size,
            default_ttl=self.config.cache_ttl_seconds
        )
        self._last_success: Dict[str, Any] = {}  # for RETURN_CACHED without cache

    def _get_cache_key(self, args: tuple, kwargs: dict) -> str:
        """Generate a cache key from arguments."""
        # Simple implementation: use str(args)+str(sorted(kwargs))
        # In production, you might want a more robust method.
        return f"{self.name}:{str(args)}:{str(sorted(kwargs.items()))}"

    async def execute_async(
        self,
        func: Callable[..., Awaitable[T]],
        *args,
        **kwargs
    ) -> FallbackResult:
        """
        Execute an async function with fallback.
        Returns FallbackResult.
        """
        start = time.perf_counter()
        cache_key = self._get_cache_key(args, kwargs)

        try:
            # Attempt primary
            result = await func(*args, **kwargs)
            duration = (time.perf_counter() - start) * 1000

            # Cache success if strategy uses cache
            if self.config.strategy in (FallbackStrategy.RETURN_CACHED,):
                self.cache.set(cache_key, result, self.config.cache_ttl_seconds)

            if METRICS_AVAILABLE:
                fallback_success.labels(fallback=self.name).inc()

            return FallbackResult(
                success=True,
                value=result,
                fallback_name=self.name,
                duration_ms=duration,
                from_cache=False
            )
        except Exception as e:
            duration = (time.perf_counter() - start) * 1000
            if self.config.log_failures:
                logger.warning(
                    "Primary operation failed for %s, applying fallback strategy %s: %s",
                    self.name, self.config.strategy.value, e, exc_info=True
                )

            if METRICS_AVAILABLE:
                fallback_triggered.labels(fallback=self.name).inc()

            # Apply fallback strategy
            return await self._apply_fallback(e, cache_key, args, kwargs, duration)

    def execute_sync(
        self,
        func: Callable[..., T],
        *args,
        **kwargs
    ) -> FallbackResult:
        """
        Execute a synchronous function with fallback.
        Returns FallbackResult.
        """
        start = time.perf_counter()
        cache_key = self._get_cache_key(args, kwargs)

        try:
            result = func(*args, **kwargs)
            duration = (time.perf_counter() - start) * 1000

            if self.config.strategy in (FallbackStrategy.RETURN_CACHED,):
                self.cache.set(cache_key, result, self.config.cache_ttl_seconds)

            if METRICS_AVAILABLE:
                fallback_success.labels(fallback=self.name).inc()

            return FallbackResult(
                success=True,
                value=result,
                fallback_name=self.name,
                duration_ms=duration,
                from_cache=False
            )
        except Exception as e:
            duration = (time.perf_counter() - start) * 1000
            if self.config.log_failures:
                logger.warning(
                    "Primary operation failed for %s, applying fallback strategy %s: %s",
                    self.name, self.config.strategy.value, e, exc_info=True
                )

            if METRICS_AVAILABLE:
                fallback_triggered.labels(fallback=self.name).inc()

            # Apply fallback strategy
            # For sync, we need to call async apply? We'll create a sync version.
            return self._apply_fallback_sync(e, cache_key, args, kwargs, duration)

    async def _apply_fallback(
        self,
        exception: Exception,
        cache_key: str,
        args: tuple,
        kwargs: dict,
        duration_ms: float
    ) -> FallbackResult:
        """Apply fallback strategy (async-aware)."""
        strategy = self.config.strategy

        if strategy == FallbackStrategy.RETURN_NONE:
            return FallbackResult(
                success=False,
                value=self.config.default_value,
                error=exception,
                fallback_name=self.name,
                duration_ms=duration_ms,
                from_cache=False
            )

        elif strategy == FallbackStrategy.RETURN_CACHED:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return FallbackResult(
                    success=True,
                    value=cached,
                    error=exception,
                    fallback_name=self.name,
                    duration_ms=duration_ms,
                    from_cache=True
                )
            elif self.config.raise_on_cache_miss:
                raise exception
            else:
                return FallbackResult(
                    success=False,
                    value=self.config.default_value,
                    error=exception,
                    fallback_name=self.name,
                    duration_ms=duration_ms,
                    from_cache=False
                )

        elif strategy == FallbackStrategy.EXECUTE_FALLBACK_FUNC:
            if self.config.fallback_func is None:
                raise ValueError("Fallback strategy EXECUTE_FALLBACK_FUNC requires fallback_func")
            try:
                # Check if fallback is async
                fb_func = self.config.fallback_func
                if asyncio.iscoroutinefunction(fb_func):
                    fb_result = await fb_func(*args, **kwargs)
                else:
                    fb_result = fb_func(*args, **kwargs)
                return FallbackResult(
                    success=True,
                    value=fb_result,
                    error=exception,
                    fallback_name=self.name,
                    duration_ms=duration_ms,
                    from_cache=False
                )
            except Exception as fb_e:
                logger.error("Fallback function also failed for %s: %s", self.name, fb_e, exc_info=True)
                if METRICS_AVAILABLE:
                    fallback_failure.labels(fallback=self.name).inc()
                # Fallback failed, re-raise original or fallback?
                raise exception from fb_e

        elif strategy == FallbackStrategy.RAISE:
            raise exception

        elif strategy == FallbackStrategy.CIRCUIT_BREAKER:
            # In a real system, you would check circuit breaker state.
            # For now, we just raise.
            raise exception

        else:
            raise ValueError(f"Unknown fallback strategy: {strategy}")

    def _apply_fallback_sync(
        self,
        exception: Exception,
        cache_key: str,
        args: tuple,
        kwargs: dict,
        duration_ms: float
    ) -> FallbackResult:
        """Synchronous version of _apply_fallback."""
        strategy = self.config.strategy

        if strategy == FallbackStrategy.RETURN_NONE:
            return FallbackResult(
                success=False,
                value=self.config.default_value,
                error=exception,
                fallback_name=self.name,
                duration_ms=duration_ms,
                from_cache=False
            )

        elif strategy == FallbackStrategy.RETURN_CACHED:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return FallbackResult(
                    success=True,
                    value=cached,
                    error=exception,
                    fallback_name=self.name,
                    duration_ms=duration_ms,
                    from_cache=True
                )
            elif self.config.raise_on_cache_miss:
                raise exception
            else:
                return FallbackResult(
                    success=False,
                    value=self.config.default_value,
                    error=exception,
                    fallback_name=self.name,
                    duration_ms=duration_ms,
                    from_cache=False
                )

        elif strategy == FallbackStrategy.EXECUTE_FALLBACK_FUNC:
            if self.config.fallback_func is None:
                raise ValueError("Fallback strategy EXECUTE_FALLBACK_FUNC requires fallback_func")
            try:
                fb_func = self.config.fallback_func
                # If it's async, we can't call it from sync. Raise error.
                if asyncio.iscoroutinefunction(fb_func):
                    raise TypeError("Cannot use async fallback function in synchronous execute")
                fb_result = fb_func(*args, **kwargs)
                return FallbackResult(
                    success=True,
                    value=fb_result,
                    error=exception,
                    fallback_name=self.name,
                    duration_ms=duration_ms,
                    from_cache=False
                )
            except Exception as fb_e:
                logger.error("Fallback function also failed for %s: %s", self.name, fb_e, exc_info=True)
                if METRICS_AVAILABLE:
                    fallback_failure.labels(fallback=self.name).inc()
                raise exception from fb_e

        elif strategy == FallbackStrategy.RAISE:
            raise exception

        elif strategy == FallbackStrategy.CIRCUIT_BREAKER:
            raise exception

        else:
            raise ValueError(f"Unknown fallback strategy: {strategy}")

    # --------------------------------------------------------------------------
    # Decorator methods
    # --------------------------------------------------------------------------

    def __call__(self, func: Callable) -> Callable:
        """
        Decorator that applies fallback to the function.
        Detects async vs sync automatically.
        """
        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                result = await self.execute_async(func, *args, **kwargs)
                if result.success:
                    return result.value
                # If fallback returned but not success, maybe raise or return None?
                # Based on strategy, result may contain error or default value.
                # We'll return the value (could be None) and let caller check.
                return result.value
            return async_wrapper
        else:
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                result = self.execute_sync(func, *args, **kwargs)
                return result.value
            return sync_wrapper

# ------------------------------------------------------------------------------
# Convenience factory
# ------------------------------------------------------------------------------

def fallback(
    name: str,
    strategy: FallbackStrategy = FallbackStrategy.RETURN_NONE,
    default_value: Any = None,
    fallback_func: Optional[FallbackFunc] = None,
    cache_ttl: float = 60.0,
    **kwargs
) -> FallbackHandler:
    """
    Create a FallbackHandler with the given configuration.
    """
    config = FallbackConfig(
        strategy=strategy,
        default_value=default_value,
        fallback_func=fallback_func,
        cache_ttl_seconds=cache_ttl,
        **kwargs
    )
    return FallbackHandler(name, config)

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------