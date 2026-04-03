# fraud_ring/utils/coalescer.py
# Prevents cache stampede: multiple concurrent requests for the same key
# wait on the same Future rather than each launching a separate fetch.

import asyncio
from typing import Callable, Dict, Generic, Optional, TypeVar

T = TypeVar("T")

class InFlightCoalescer(Generic[T]):
    """
    For any key, ensures only one coroutine executes at a time.
    All other callers for the same key await the same Future.

    Usage:
        coalescer = InFlightCoalescer()
        result = await coalescer.get_or_compute(key, lambda: fetch(key))

    Thread safety: asyncio single-threaded — no locks needed.
    """

    def __init__(self) -> None:
        self._in_flight: Dict[str, asyncio.Future] = {}

    async def get_or_compute(
        self, key: str, compute_fn: Callable[[], "Coroutine[T]"]
    ) -> T:
        """
        If a computation for `key` is already in flight: await its result.
        If not: start a new computation, register it, await it.

        Guarantees:
          - compute_fn called exactly once per key per in-flight window
          - All concurrent callers receive the same result
          - On exception: exception propagated to all waiters; key cleaned up
        """
        if key in self._in_flight:
            return await asyncio.shield(self._in_flight[key])

        loop = asyncio.get_event_loop()
        future: asyncio.Future = loop.create_future()
        self._in_flight[key] = future

        try:
            result = await compute_fn()
            future.set_result(result)
            return result
        except Exception as exc:
            future.set_exception(exc)
            raise
        finally:
            # Always clean up — even on exception
            self._in_flight.pop(key, None)

    def in_flight_count(self) -> int:
        return len(self._in_flight)