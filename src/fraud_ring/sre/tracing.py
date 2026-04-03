# sre/tracing.py
# v7 — Distributed tracing configuration and utilities (OpenTelemetry)

import os
import logging
from contextlib import contextmanager
from functools import wraps
from typing import Optional, Dict, Any, Callable, Union, Awaitable
import asyncio

# ------------------------------------------------------------------------------
# OpenTelemetry imports (optional, graceful fallback if not installed)
# ------------------------------------------------------------------------------

try:
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.threading import ThreadingInstrumentor
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
        SimpleSpanProcessor,
    )
    from opentelemetry.trace import Span, Status, StatusCode
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    from opentelemetry.propagate import set_global_textmap, get_global_textmap

    OPENTELEMETRY_AVAILABLE = True
except ImportError:
    OPENTELEMETRY_AVAILABLE = False
    # Define dummy classes/functions to avoid errors when not installed
    class DummyTracer:
        def start_span(self, name, **kwargs):
            return DummySpan()
        def start_as_current_span(self, name, **kwargs):
            return DummySpan()
    class DummySpan:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def set_attribute(self, key, value): pass
        def set_status(self, status, description=None): pass
        def end(self): pass
        def is_recording(self): return False
    class DummyTrace:
        def get_current_span(self): return DummySpan()
        def set_span_in_context(self, span): return {}
        @staticmethod
        def get_tracer(*args, **kwargs): return DummyTracer()
    trace = DummyTrace()
    StatusCode = type('StatusCode', (), {'OK': 'ok', 'ERROR': 'error'})
    Status = lambda status_code, description=None: None

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

_TRACER_PROVIDER_INITIALIZED = False

def setup_tracing(
    service_name: str = "fraud-ring",
    otlp_endpoint: Optional[str] = None,
    console_export: bool = False,
    instrument_threading: bool = True,
) -> None:
    """
    Initialize OpenTelemetry tracing.

    Args:
        service_name: Name of the service for resource attribution.
        otlp_endpoint: OTLP gRPC endpoint (e.g., "http://jaeger:4317").
                       If None, tries OTEL_EXPORTER_OTLP_ENDPOINT env var.
        console_export: Whether to also export spans to console (for debugging).
        instrument_threading: Whether to instrument threading (enables span context
                              propagation across threads).
    """
    global _TRACER_PROVIDER_INITIALIZED
    if _TRACER_PROVIDER_INITIALIZED:
        logger.debug("Tracing already initialized, skipping")
        return

    if not OPENTELEMETRY_AVAILABLE:
        logger.warning("OpenTelemetry not installed, tracing disabled")
        return

    # Set up resource
    resource = Resource(attributes={
        SERVICE_NAME: service_name,
    })

    # Create tracer provider
    provider = TracerProvider(resource=resource)

    # Add exporters
    if otlp_endpoint is None:
        otlp_endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")

    if otlp_endpoint:
        otlp_exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
        provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
        logger.info(f"OTLP tracing enabled, endpoint: {otlp_endpoint}")

    if console_export or os.environ.get("OTEL_TRACES_EXPORTER") == "console":
        console_exporter = ConsoleSpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(console_exporter))
        logger.info("Console span exporter enabled")

    # Set global tracer provider
    trace.set_tracer_provider(provider)

    # Instrument threading if requested
    if instrument_threading:
        try:
            ThreadingInstrumentor().instrument()
            logger.debug("Threading instrumented for trace context propagation")
        except Exception as e:
            logger.warning(f"Failed to instrument threading: {e}")

    # Set trace context propagator (default is W3C TraceContext)
    # This is already the default, but we ensure it
    set_global_textmap(TraceContextTextMapPropagator())

    _TRACER_PROVIDER_INITIALIZED = True
    logger.info(f"Tracing initialized for service: {service_name}")

# ------------------------------------------------------------------------------
# Tracer accessor
# ------------------------------------------------------------------------------

def get_tracer(name: str = "fraud_ring", version: str = "7.0") -> trace.Tracer:
    """
    Get a tracer for the given module name.
    """
    if not OPENTELEMETRY_AVAILABLE:
        return trace.get_tracer(name, version)  # dummy tracer
    return trace.get_tracer(name, version)

# ------------------------------------------------------------------------------
# Decorator for tracing functions (sync and async)
# ------------------------------------------------------------------------------

def trace_function(
    span_name: Optional[str] = None,
    attributes: Optional[Dict[str, Any]] = None,
    capture_args: bool = False,
    capture_result: bool = False,
) -> Callable:
    """
    Decorator to trace a function execution.

    Args:
        span_name: Name of the span (defaults to function name).
        attributes: Static attributes to add to the span.
        capture_args: If True, capture function arguments as span attributes (careful with PII).
        capture_result: If True, capture return value as span attribute (careful with PII).

    Usage:
        @trace_function()
        def my_func(x):
            return x * 2

        @trace_function(span_name="process_transaction", attributes={"component": "ingestion"})
        async def process(txn):
            ...
    """
    def decorator(func):
        is_async = asyncio.iscoroutinefunction(func)
        tracer = get_tracer(func.__module__)

        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            name = span_name or func.__qualname__
            with tracer.start_as_current_span(name) as span:
                if attributes:
                    for k, v in attributes.items():
                        span.set_attribute(k, str(v))
                if capture_args:
                    # Be careful with PII; just log argument types/count
                    span.set_attribute("arg_count", len(args))
                    span.set_attribute("kwarg_count", len(kwargs))
                try:
                    result = await func(*args, **kwargs)
                    if capture_result:
                        # Only capture type, not full value (risk of PII)
                        span.set_attribute("result_type", type(result).__name__)
                    span.set_status(StatusCode.OK)
                    return result
                except Exception as e:
                    span.record_exception(e)
                    span.set_status(StatusCode.ERROR, str(e))
                    raise
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            name = span_name or func.__qualname__
            with tracer.start_as_current_span(name) as span:
                if attributes:
                    for k, v in attributes.items():
                        span.set_attribute(k, str(v))
                if capture_args:
                    span.set_attribute("arg_count", len(args))
                    span.set_attribute("kwarg_count", len(kwargs))
                try:
                    result = func(*args, **kwargs)
                    if capture_result:
                        span.set_attribute("result_type", type(result).__name__)
                    span.set_status(StatusCode.OK)
                    return result
                except Exception as e:
                    span.record_exception(e)
                    span.set_status(StatusCode.ERROR, str(e))
                    raise

        return async_wrapper if is_async else sync_wrapper
    return decorator

# ------------------------------------------------------------------------------
# Context manager for manual tracing
# ------------------------------------------------------------------------------

@contextmanager
def trace_span(
    name: str,
    attributes: Optional[Dict[str, Any]] = None,
    tracer_name: str = "fraud_ring",
):
    """
    Context manager to create a span.

    Usage:
        with trace_span("redis_get", attributes={"key": user_id}):
            value = redis.get(key)
    """
    tracer = get_tracer(tracer_name)
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, str(v))
        yield span

# ------------------------------------------------------------------------------
# Utilities for injecting/extracting trace context into/from Kafka headers
# ------------------------------------------------------------------------------

def inject_trace_context_into_headers(headers: Dict[str, str]) -> Dict[str, str]:
    """
    Inject current trace context into a dictionary of headers (for Kafka).
    """
    if not OPENTELEMETRY_AVAILABLE:
        return headers
    propagator = get_global_textmap()
    carrier = headers.copy()
    propagator.inject(carrier)
    return carrier

def extract_trace_context_from_headers(headers: Dict[str, str]) -> trace.SpanContext:
    """
    Extract trace context from headers and set as current.
    Returns the extracted span context (or None).
    """
    if not OPENTELEMETRY_AVAILABLE:
        return None
    propagator = get_global_textmap()
    ctx = propagator.extract(carrier=headers)
    return ctx

def set_trace_context_from_headers(headers: Dict[str, str]):
    """
    Extract trace context from headers and attach to current context.
    """
    ctx = extract_trace_context_from_headers(headers)
    if ctx:
        trace.set_span_in_context(trace.get_current_span(), ctx)

# ------------------------------------------------------------------------------
# Helper to add common attributes to a span (e.g., mode_id, node_id)
# ------------------------------------------------------------------------------

def add_span_attributes(span: trace.Span, **kwargs):
    """Convenience to add attributes to a span."""
    for key, value in kwargs.items():
        if value is not None:
            span.set_attribute(key, str(value))

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------