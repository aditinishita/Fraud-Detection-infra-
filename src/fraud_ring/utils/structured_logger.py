# fraud_ring/utils/structured_logger.py
# Wraps stdlib logging with canonical JSON field schema.
# Every log call goes through this — no free-form logger.info strings.

import logging, json, time
from typing import Any, Optional

class StructuredLogger:
    """
    All log events use canonical fields.
    Downstream: Loki/Elasticsearch parses by field name.
    """

    def __init__(self, name: str) -> None:
        self._log = logging.getLogger(name)

    def _emit(self, level: int, event: str, **fields: Any) -> None:
        record = {
            "event":      event,
            "timestamp":  time.time(),
            "logger":     self._log.name,
            **{k: v for k, v in fields.items() if v is not None},
        }
        self._log.log(level, json.dumps(record))

    def info(self, event: str, **fields: Any) -> None:
        self._emit(logging.INFO, event, **fields)

    def error(self, event: str, **fields: Any) -> None:
        self._emit(logging.ERROR, event, **fields)

    def warning(self, event: str, **fields: Any) -> None:
        self._emit(logging.WARNING, event, **fields)

    def debug(self, event: str, **fields: Any) -> None:
        self._emit(logging.DEBUG, event, **fields)

    # ── Canonical events (exhaustive — new events added here, not inline) ──

    def graph_fetch_started(self, transaction_id: str, mode: str, budget_ms: int) -> None:
        self._emit(logging.DEBUG, "graph_fetch_started",
                   transaction_id=transaction_id, mode=mode, budget_ms=budget_ms)

    def graph_fetch_timeout(self, transaction_id: str, hop: int, latency_ms: float) -> None:
        self._emit(logging.WARNING, "graph_fetch_timeout",
                   transaction_id=transaction_id, hop=hop, latency_ms=round(latency_ms, 2))

    def graph_fetch_complete(self, transaction_id: str, node_count: int,
                             edge_count: int, latency_ms: float) -> None:
        self._emit(logging.DEBUG, "graph_fetch_complete",
                   transaction_id=transaction_id, node_count=node_count,
                   edge_count=edge_count, latency_ms=round(latency_ms, 2))

    def hot_write_failed(self, transaction_id: str, error: str, attempt: int) -> None:
        self._emit(logging.ERROR, "hot_write_failed",
                   transaction_id=transaction_id, error=error, attempt=attempt)

    def hot_write_dlq(self, transaction_id: str, reason: str) -> None:
        self._emit(logging.ERROR, "hot_write_dlq",
                   transaction_id=transaction_id, reason=reason)

    def degree_cap_enforced(self, node_type: str, node_id: str,
                            pruned: int, edge_type: str) -> None:
        self._emit(logging.DEBUG, "degree_cap_enforced",
                   node_type=node_type, node_id=node_id[:8],
                   pruned=pruned, edge_type=edge_type)

    def inference_started(self, transaction_id: str, mode: str) -> None:
        self._emit(logging.DEBUG, "inference_started",
                   transaction_id=transaction_id, mode=mode)

    def inference_complete(self, transaction_id: str, score: float,
                           method: str, latency_ms: float, mode: str) -> None:
        self._emit(logging.INFO, "inference_complete",
                   transaction_id=transaction_id, score=round(score, 4),
                   method=method, latency_ms=round(latency_ms, 2), mode=mode)

    def inference_fallback(self, transaction_id: str, reason: str,
                           latency_ms: float) -> None:
        self._emit(logging.WARNING, "inference_fallback",
                   transaction_id=transaction_id, reason=reason,
                   latency_ms=round(latency_ms, 2))

    def sla_breach_imminent(self, transaction_id: str,
                            elapsed_ms: float, budget_ms: int) -> None:
        self._emit(logging.WARNING, "sla_breach_imminent",
                   transaction_id=transaction_id,
                   elapsed_ms=round(elapsed_ms, 2), budget_ms=budget_ms)

    def cold_start_used(self, node_type: str, node_id: str,
                        method: str, distance: float) -> None:
        self._emit(logging.DEBUG, "cold_start_used",
                   node_type=node_type, node_id=node_id[:8],
                   method=method, distance=round(distance, 3))

    def triton_batch_sent(self, batch_size: int, latency_ms: float) -> None:
        self._emit(logging.DEBUG, "triton_batch_sent",
                   batch_size=batch_size, latency_ms=round(latency_ms, 2))

    def faiss_flush(self, node_type: str, count: int, latency_ms: float) -> None:
        self._emit(logging.INFO, "faiss_flush",
                   node_type=node_type, count=count, latency_ms=round(latency_ms, 2))

    def feature_hydration_partial(self, transaction_id: str,
                                   missing_count: int) -> None:
        self._emit(logging.DEBUG, "feature_hydration_partial",
                   transaction_id=transaction_id, missing_count=missing_count)

    def cache_stampede_coalesced(self, key: str, waiters: int) -> None:
        self._emit(logging.DEBUG, "cache_stampede_coalesced",
                   key=key[:32], waiters=waiters)

    def startup_complete(self, model_version: str,
                         feature_schema_version: str) -> None:
        self._emit(logging.INFO, "startup_complete",
                   model_version=model_version,
                   feature_schema_version=feature_schema_version)

    def shutdown_started(self, component: str) -> None:
        self._emit(logging.INFO, "shutdown_started", component=component)

    def shutdown_complete(self, component: str, tasks_cancelled: int) -> None:
        self._emit(logging.INFO, "shutdown_complete",
                   component=component, tasks_cancelled=tasks_cancelled)