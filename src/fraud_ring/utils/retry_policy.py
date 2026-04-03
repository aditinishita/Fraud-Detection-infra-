# utils/retry_policy.py
# v7 — Retry decorators for async and sync functions

import asyncio
import functools
import logging
from typing import Callable, TypeVar, Any, Optional, Union

T = TypeVar('T')

logger = logging.getLogger(__name__)

def retry_async(
    max_attempts: int = 3,
    base_delay: float = 0.1,
    max_delay: float = 5.0,
    exponential: bool = True,
    retry_exceptions: tuple = (Exception,),
):
    """
    Async retry decorator.

    Args:
        max_attempts: Maximum number of attempts (including first).
        base_delay: Initial delay in seconds.
        max_delay: Maximum delay in seconds.
        exponential: If True, delay increases exponentially (base_delay * 2^(attempt-1)).
        retry_exceptions: Tuple of exceptions that trigger a retry.
    """
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except retry_exceptions as e:
                    last_exception = e
                    if attempt == max_attempts:
                        logger.error(f"Function {func.__name__} failed after {max_attempts} attempts")
                        raise
                    delay = base_delay * (2 ** (attempt - 1)) if exponential else base_delay
                    delay = min(delay, max_delay)
                    logger.warning(f"Attempt {attempt} failed for {func.__name__}: {e}. Retrying in {delay:.2f}s")
                    await asyncio.sleep(delay)
            raise last_exception
        return wrapper
    return decorator


def retry_sync(
    max_attempts: int = 3,
    base_delay: float = 0.1,
    max_delay: float = 5.0,
    exponential: bool = True,
    retry_exceptions: tuple = (Exception,),
):
    """
    Sync retry decorator.
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            import time
            last_exception = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except retry_exceptions as e:
                    last_exception = e
                    if attempt == max_attempts:
                        logger.error(f"Function {func.__name__} failed after {max_attempts} attempts")
                        raise
                    delay = base_delay * (2 ** (attempt - 1)) if exponential else base_delay
                    delay = min(delay, max_delay)
                    logger.warning(f"Attempt {attempt} failed for {func.__name__}: {e}. Retrying in {delay:.2f}s")
                    time.sleep(delay)
            raise last_exception
        return wrapper
    return decorator