# sre/metrics.py
# v7 — Prometheus metrics definitions for the entire fraud ring detection system

import time
from typing import Dict, List, Optional
from prometheus_client import (
    Counter, Gauge, Histogram, Summary,
    generate_latest, REGISTRY, start_http_server,
    CollectorRegistry, multiprocess
)
import prometheus_client

# ------------------------------------------------------------------------------
# Registry configuration (supports multiprocess mode for Gunicorn/uWSGI)
# ------------------------------------------------------------------------------

import os
_MULTIPROC_DIR = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
if _MULTIPROC_DIR:
    multiprocess.MultiProcessCollector(REGISTRY)

# ------------------------------------------------------------------------------
# General system metrics
# ------------------------------------------------------------------------------

http_requests_total = Counter(
    'http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint', 'status']
)

http_request_duration_seconds = Histogram(
    'http_request_duration_seconds',
    'HTTP request latency',
    ['method', 'endpoint'],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
)

app_info = Gauge(
    'app_info',
    'Application version information',
    ['version', 'commit']
)

# ------------------------------------------------------------------------------
# Kafka metrics
# ------------------------------------------------------------------------------

kafka_hot_tier_lag = Gauge(
    'kafka_hot_tier_lag',
    'Hot tier consumer lag',
    ['consumer_group', 'topic', 'partition']
)

kafka_archival_tier_lag = Gauge(
    'kafka_archival_tier_lag',
    'Archival tier consumer lag',
    ['consumer_group', 'topic', 'partition']
)

kafka_compaction_ratio = Gauge(
    'kafka_compaction_ratio',
    'Compaction ratio for graph_state_compacted topic',
    ['topic']
)

kafka_messages_consumed = Counter(
    'kafka_messages_consumed_total',
    'Total messages consumed from Kafka',
    ['consumer_group', 'topic']
)

# ------------------------------------------------------------------------------
# Graph storage metrics
# ------------------------------------------------------------------------------

graph_redis_cache_size = Gauge(
    'graph_redis_cache_size',
    'Number of keys in Redis graph cache',
    ['tier']
)

graph_storage_operation_duration = Histogram(
    'graph_storage_operation_duration_seconds',
    'Duration of graph storage operations',
    ['operation', 'tier'],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1)
)

graph_storage_errors = Counter(
    'graph_storage_errors_total',
    'Total errors in graph storage operations',
    ['operation', 'tier']
)

# ------------------------------------------------------------------------------
# Importance sampling metrics
# ------------------------------------------------------------------------------

importance_sampler_ring_signal_ratio = Histogram(
    'importance_sampler_ring_signal_ratio',
    'Fraction of sampled neighbors that are ring-signal edge types',
    buckets=(0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
)

importance_sampler_degree_original = Histogram(
    'importance_sampler_degree_original',
    'Degree of original neighbors (before sampling)',
    buckets=(1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
)

importance_sampler_degree_sampled = Histogram(
    'importance_sampler_degree_sampled',
    'Degree of sampled neighbors',
    buckets=(1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
)

# ------------------------------------------------------------------------------
# Triton inference metrics
# ------------------------------------------------------------------------------

triton_inference_duration = Histogram(
    'triton_inference_duration_seconds',
    'End-to-end inference latency',
    ['model_name', 'model_version'],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5)
)

triton_batch_size = Histogram(
    'triton_batch_size',
    'Actual batch size used in inference',
    ['model_name'],
    buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256)
)

triton_batch_delay_ms = Gauge(
    'triton_batch_delay_ms',
    'Current Triton max_batch_delay setting'
)

triton_max_batch_size_setting = Gauge(
    'triton_max_batch_size',
    'Current Triton max_batch_size setting'
)

triton_requests_total = Counter(
    'triton_requests_total',
    'Total inference requests',
    ['model_name', 'status']
)

# ------------------------------------------------------------------------------
# Cold start / FAISS metrics
# ------------------------------------------------------------------------------

faiss_index_size = Gauge(
    'faiss_index_size',
    'Live FAISS index size',
    ['node_type']
)

faiss_delta_buffer_size = Gauge(
    'faiss_delta_buffer_size',
    'Unflushed delta buffer size',
    ['node_type']
)

faiss_incremental_flush_latency = Histogram(
    'faiss_incremental_flush_latency_seconds',
    'Time to flush delta buffer to FAISS index',
    ['node_type']
)

cold_start_requests = Counter(
    'cold_start_requests_total',
    'Total cold start requests',
    ['node_type', 'result']
)

# ------------------------------------------------------------------------------
# Load shedding metrics
# ------------------------------------------------------------------------------

load_shedder_current_tps = Gauge(
    'load_shedder_current_tps',
    'Current requests per second (smoothed)'
)

load_shedder_mode = Counter(
    'load_shedder_mode_total',
    'Load shedding mode selections',
    ['mode']
)

load_shedder_shed_requests = Counter(
    'load_shedder_shed_requests_total',
    'Total requests rejected due to load shedding'
)

# ------------------------------------------------------------------------------
# DLQ replay metrics
# ------------------------------------------------------------------------------

dlq_replay_events_total = Counter(
    'dlq_replay_events_total',
    'Events replayed from DLQ'
)

dlq_replay_late_events = Counter(
    'dlq_replay_late_events_total',
    'Events too old to replay, routed to backfiller'
)

dlq_replay_window_span_seconds = Histogram(
    'dlq_replay_window_span_seconds',
    'Time span of event timestamps within each replay window',
    buckets=(1, 10, 60, 300, 600, 1800, 3600)
)

# ------------------------------------------------------------------------------
# Mode-aware training metrics
# ------------------------------------------------------------------------------

training_mode_auc = Gauge(
    'training_mode_auc',
    'Per-mode AUC after each epoch',
    ['mode']
)

training_sampling_ratio = Gauge(
    'training_sampling_ratio',
    'Current sampling ratio per mode',
    ['mode']
)

# ------------------------------------------------------------------------------
# System resource metrics
# ------------------------------------------------------------------------------

app_gc_collections = Counter(
    'app_gc_collections_total',
    'Number of garbage collections',
    ['generation']
)

app_thread_count = Gauge(
    'app_thread_count',
    'Number of threads currently running'
)

# ------------------------------------------------------------------------------
# Additional metrics for subgraph fetch, scoring, etc.
# ------------------------------------------------------------------------------

subgraph_fetch_latency = Histogram(
    'subgraph_fetch_latency_seconds',
    'Latency to fetch subgraph',
    ['mode'],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
)

subgraph_cache_hit = Counter(
    'subgraph_cache_hit_total',
    'Number of subgraph cache hits',
    ['mode']
)

scoring_latency = Histogram(
    'scoring_latency_seconds',
    'Total scoring latency',
    ['mode'],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
)

scoring_mode_distribution = Counter(
    'scoring_mode_distribution_total',
    'Number of scores per mode',
    ['mode']
)

scoring_cache_hit = Counter(
    'scoring_cache_hit_total',
    'Number of scoring cache hits',
    ['mode']
)

scoring_fallback_triggered = Counter(
    'scoring_fallback_triggered_total',
    'Number of times scoring fell back to fallback mode',
    ['mode', 'error_type']
)

ingestion_errors = Counter(
    'ingestion_errors_total',
    'Number of ingestion errors',
    ['error_type']
)

ingestion_latency = Histogram(
    'ingestion_latency_seconds',
    'Latency of ingestion processing',
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5)
)

latency_budget_exceeded = Counter(
    'latency_budget_exceeded_total',
    'Number of requests that exceeded latency budget',
    ['mode']
)

auth_requests_total = Counter(
    'auth_requests_total',
    'Total authentication requests',
    ['roles', 'allowed']
)

auth_failures_total = Counter(
    'auth_failures_total',
    'Total authentication failures',
    ['reason']
)

drift_detected = Counter(
    'drift_detected_total',
    'Number of drift detection events',
    ['feature', 'type']
)

drift_statistic = Gauge(
    'drift_statistic',
    'Current drift statistic value',
    ['feature', 'stat']
)

fallback_triggered = Counter(
    'fallback_triggered_total',
    'Number of times fallback was triggered',
    ['fallback']
)

fallback_success = Counter(
    'fallback_success_total',
    'Number of successful fallback executions',
    ['fallback']
)

fallback_failure = Counter(
    'fallback_failure_total',
    'Number of failed fallback executions',
    ['fallback']
)

circuit_breaker_state = Gauge(
    'circuit_breaker_state',
    'Current state of circuit breaker (0=closed,1=open,2=half_open)',
    ['circuit']
)

circuit_breaker_requests_total = Counter(
    'circuit_breaker_requests_total',
    'Total requests through circuit breaker',
    ['circuit']
)

circuit_breaker_failures_total = Counter(
    'circuit_breaker_failures_total',
    'Total failures recorded by circuit breaker',
    ['circuit']
)

circuit_breaker_success_total = Counter(
    'circuit_breaker_success_total',
    'Total successes recorded by circuit breaker',
    ['circuit']
)

circuit_breaker_open_duration_seconds = Histogram(
    'circuit_breaker_open_duration_seconds',
    'Duration circuit was open',
    ['circuit']
)

late_event_backfiller_queue_size = Gauge(
    'late_event_backfiller_queue_size',
    'Size of late event queue',
    ['entity_type']
)

late_event_backfiller_processed = Counter(
    'late_event_backfiller_processed_total',
    'Number of late events processed',
    ['entity_type']
)

late_event_backfiller_errors = Counter(
    'late_event_backfiller_errors_total',
    'Number of late event processing errors',
    ['error_type']
)

# ------------------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------------------

def start_metrics_server(port: int = 8000, addr: str = '0.0.0.0'):
    start_http_server(port, addr)
    print(f"Prometheus metrics server started on {addr}:{port}")

def get_metrics():
    return generate_latest(REGISTRY)

class Timer:
    def __init__(self, histogram: Histogram, labels: Optional[Dict[str, str]] = None):
        self.histogram = histogram
        self.labels = labels or {}
        self.start_time = None

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        duration = time.perf_counter() - self.start_time
        if self.labels:
            self.histogram.labels(**self.labels).observe(duration)
        else:
            self.histogram.observe(duration)