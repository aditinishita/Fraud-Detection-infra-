# inference/api.py — corrected version with simplified scoring endpoint
import asyncio
import logging
import time
import os
from typing import Dict, Any, Optional
from pydantic import BaseModel

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Standard logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Optional imports – if any fail, we run in degraded mode
# ------------------------------------------------------------------------------
COMPONENTS_AVAILABLE = True
try:
    from fraud_ring.inference.load_shedder import LoadShedder, DegradationMode, LoadSheddingError
    from fraud_ring.inference.scorer import Scorer, ScorerConfig
    from fraud_ring.inference.triton_client import TritonClient
    from fraud_ring.inference.cold_start import IncrementalFAISSUpdater, ColdStartHandler
    from fraud_ring.inference.adaptive_batch_controller import TritonAdaptiveBatchController
    from fraud_ring.graph.write_coordinator import GraphWriteCoordinator, GraphWriteCoordinatorConfig
    from fraud_ring.graph.storage import create_storage_from_config
    from fraud_ring.features.computers import FeatureComputer, create_feature_computer
    from fraud_ring.features.temporal import TemporalFeatureComputer
    from fraud_ring.features.store import FeatureStore, create_feature_store
    from fraud_ring.security.auth import AuthService, AuthDependency, AuthToken
    from fraud_ring.security.rbac import require_permission, Permission, get_rbac_service
    from fraud_ring.sre.metrics import (
        http_requests_total,
        http_request_duration_seconds,
        get_metrics,
        start_metrics_server,
    )
    from fraud_ring.sre.tracing import setup_tracing, trace_span, get_tracer
except ImportError as e:
    COMPONENTS_AVAILABLE = False
    logger.warning(f"Some components missing: {e}. Running in degraded mode.")
    # Dummy classes to avoid NameError
    class Dummy: pass
    LoadShedder = Dummy
    DegradationMode = Dummy
    LoadSheddingError = Exception
    Scorer = Dummy
    ScorerConfig = Dummy
    TritonClient = Dummy
    IncrementalFAISSUpdater = Dummy
    ColdStartHandler = Dummy
    TritonAdaptiveBatchController = Dummy
    GraphWriteCoordinator = Dummy
    GraphWriteCoordinatorConfig = Dummy
    create_storage_from_config = lambda *a, **k: None
    FeatureComputer = Dummy
    create_feature_computer = lambda *a, **k: None
    TemporalFeatureComputer = Dummy
    FeatureStore = Dummy
    create_feature_store = lambda *a, **k: None
    AuthService = Dummy
    AuthDependency = Dummy
    AuthToken = Dummy
    require_permission = lambda *a, **k: lambda f: f
    Permission = Dummy
    get_rbac_service = lambda: None
    http_requests_total = None
    http_request_duration_seconds = None
    get_metrics = lambda: b""
    start_metrics_server = lambda *a, **k: None
    setup_tracing = lambda *a, **k: None
    trace_span = lambda *a, **k: lambda f: f
    get_tracer = lambda *a, **k: None

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
class APIConfig:
    def __init__(self):
        self.host = os.environ.get("API_HOST", "0.0.0.0")
        self.port = int(os.environ.get("API_PORT", "8000"))
        self.debug = os.environ.get("API_DEBUG", "false").lower() == "true"
        self.cors_origins = os.environ.get("CORS_ORIGINS", "*").split(",")
        self.enable_metrics_server = os.environ.get("ENABLE_METRICS_SERVER", "true").lower() == "true"
        self.metrics_port = int(os.environ.get("METRICS_PORT", "8001"))
        self.enable_tracing = os.environ.get("ENABLE_TRACING", "false").lower() == "true"
        self.tracing_endpoint = os.environ.get("TRACING_ENDPOINT", "http://jaeger:4317")
        self.enable_auth = os.environ.get("ENABLE_AUTH", "false").lower() == "true"
        self.service_name = os.environ.get("SERVICE_NAME", "fraud-ring-scorer")

config = APIConfig()
app = FastAPI(title="OpenPayRisk Fraud Ring Detection API", version="7.0")

# Global component instances
load_shedder = None
scorer = None
graph_coordinator = None
feature_computer = None
feature_store = None
triton_client = None
cold_start_handler = None
adaptive_batch_controller = None
auth_service = None
auth_dependency = None
graph_storage = None
temporal_computer = None

# ------------------------------------------------------------------------------
# Lifespan events
# ------------------------------------------------------------------------------
@app.on_event("startup")
async def startup():
    global load_shedder, scorer, graph_coordinator, feature_computer
    global feature_store, triton_client, cold_start_handler, adaptive_batch_controller
    global auth_service, auth_dependency, graph_storage, temporal_computer

    logger.info("Starting Fraud Ring API v7")

    if not COMPONENTS_AVAILABLE:
        logger.warning("Components not fully loaded; running in degraded mode.")
        return

    try:
        # Setup tracing
        if config.enable_tracing:
            setup_tracing(service_name=config.service_name, otlp_endpoint=config.tracing_endpoint)
            logger.info("Tracing enabled")

        # Start metrics server
        if config.enable_metrics_server:
            start_metrics_server(port=config.metrics_port)
            logger.info(f"Metrics server started on port {config.metrics_port}")

        # Initialize graph storage
        storage_config = {
            "graph_shards": int(os.environ.get("GRAPH_SHARDS", "64")),
            "redis": {
                "host": os.environ.get("REDIS_HOST", "localhost"),
                "port": int(os.environ.get("REDIS_PORT", "6379")),
                "db": int(os.environ.get("REDIS_DB", "0")),
            },
            "warm_db_path": os.environ.get("WARM_DB_PATH", "/data/warm_graph"),
            "s3": {
                "bucket": os.environ.get("S3_BUCKET", "fraud-ring-graph"),
                "prefix": os.environ.get("S3_PREFIX", "graph/"),
            },
        }
        graph_storage = await create_storage_from_config(storage_config)

        # Feature store
        feature_store = await create_feature_store(graph_storage)

        # Temporal computer
        temporal_computer = TemporalFeatureComputer()

        # Feature computer
        feature_computer = await create_feature_computer(feature_store, graph_storage)

        # Graph write coordinator
        graph_coordinator = GraphWriteCoordinator(
            graph=graph_storage,
            feature_computer=feature_computer,
            config=GraphWriteCoordinatorConfig()
        )

        # Triton client
        triton_url = os.environ.get("TRITON_URL", "localhost:8001")
        triton_client = TritonClient(url=triton_url, model_name="heterognn", model_version="1")

        # FAISS cold start
        faiss_updater = IncrementalFAISSUpdater()
        cold_start_handler = ColdStartHandler(faiss_updater, feature_store)

        # Load shedder
        load_shedder = LoadShedder()

        # Scorer
        scorer_config = ScorerConfig(
            cache_ttl_seconds=int(os.environ.get("SCORE_CACHE_TTL", "300")),
            max_cache_size=int(os.environ.get("SCORE_CACHE_MAX_SIZE", "100000")),
            enable_cold_start=os.environ.get("ENABLE_COLD_START", "true").lower() == "true",
            cold_start_k=int(os.environ.get("COLD_START_K", "5")),
            fallback_score=float(os.environ.get("FALLBACK_SCORE", "0.5")),
        )
        scorer = Scorer(
            load_shedder=load_shedder,
            graph_coordinator=graph_coordinator,
            feature_computer=feature_computer,
            triton_client=triton_client,
            cold_start_handler=cold_start_handler,
            config=scorer_config,
        )

        # Adaptive batch controller
        adaptive_batch_controller = TritonAdaptiveBatchController(
            triton_client=triton_client,
            load_shedder=load_shedder,
            update_interval_seconds=10,
        )

        # Authentication
        if config.enable_auth:
            auth_service = AuthService()
            auth_dependency = AuthDependency(auth_service, auto_error=True)
            logger.info("Authentication enabled")

        logger.info("All components initialized successfully")
    except Exception as e:
        logger.error(f"Component initialization failed: {e}", exc_info=True)
        logger.warning("Running in degraded mode without full functionality")

@app.on_event("shutdown")
async def shutdown():
    logger.info("Shutting down Fraud Ring API")
    # Cleanup would go here

# ------------------------------------------------------------------------------
# Middleware
# ------------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """Record HTTP request metrics if available."""
    start_time = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start_time
    if http_requests_total is not None:
        http_requests_total.labels(
            method=request.method,
            endpoint=request.url.path,
            status=response.status_code,
        ).inc()
    if http_request_duration_seconds is not None:
        http_request_duration_seconds.labels(
            method=request.method,
            endpoint=request.url.path,
        ).observe(duration)
    return response

# ------------------------------------------------------------------------------
# Models
# ------------------------------------------------------------------------------
class ScoreRequest(BaseModel):
    transaction_id: str
    user_id: str
    device_id: str
    ip_address: str
    merchant_id: str
    amount: float
    timestamp_utc: float
    currency: str = "USD"
    payment_method: str = "credit_card"
    phone: Optional[str] = None
    email_domain: Optional[str] = None

class ScoreResponse(BaseModel):
    score: float
    mode: str
    latency_ms: float
    from_cache: bool
    cold_start_used: bool
    explanation: Optional[Dict[str, Any]] = None

# ------------------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------------------
@app.get("/v1/health", tags=["Health"])
async def health() -> Dict[str, Any]:
    return {
        "status": "healthy" if COMPONENTS_AVAILABLE else "degraded",
        "version": "7.0",
        "timestamp": time.time(),
        "components_loaded": COMPONENTS_AVAILABLE,
    }

@app.get("/metrics", response_class=PlainTextResponse, tags=["Monitoring"])
async def metrics():
    """Prometheus metrics endpoint."""
    if get_metrics is None:
        return PlainTextResponse("# Metrics disabled")
    return get_metrics()

@app.post("/v1/score", response_model=ScoreResponse, tags=["Scoring"])
async def score_transaction(request: ScoreRequest):
    """
    Score a single transaction. Returns 0.5 if components not fully loaded.
    """
    if not COMPONENTS_AVAILABLE or scorer is None:
        # Degraded mode: return dummy score
        latency = 10.0
        return JSONResponse(content={
            "score": 0.5,
            "mode": "FALLBACK",
            "latency_ms": latency,
            "from_cache": False,
            "cold_start_used": False,
            "explanation": None,
        })

    try:
        result = await scorer.score_transaction(
            transaction_id=request.transaction_id,
            user_id=request.user_id,
            device_id=request.device_id,
            ip_address=request.ip_address,
            merchant_id=request.merchant_id,
            amount=request.amount,
            timestamp=request.timestamp_utc,
            currency=request.currency,
            payment_method=request.payment_method,
            extra_features={"phone": request.phone, "email_domain": request.email_domain},
        )
        return JSONResponse(content=result)
    except LoadSheddingError as e:
        return JSONResponse(
            status_code=503,
            content={
                "score": 0.5,
                "mode": "FALLBACK",
                "latency_ms": 0,
                "from_cache": False,
                "cold_start_used": False,
                "error": str(e),
            }
        )
    except Exception as e:
        logger.error(f"Scoring failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal scoring error")

@app.post("/v1/explain", tags=["Explainability"])
async def explain_transaction(
    request: ScoreRequest,
    auth_token: Optional[AuthToken] = Depends(auth_dependency) if config.enable_auth else None,
):
    """Explanation endpoint – returns dummy explanation."""
    # Authentication check if enabled
    if config.enable_auth:
        if not get_rbac_service() or not get_rbac_service().has_permission(auth_token, Permission.SCORE_DEBUG):
            raise HTTPException(status_code=403, detail="Insufficient permissions")
    # Dummy explanation
    return {
        "transaction_id": request.transaction_id,
        "score": 0.87,
        "important_features": [
            {"feature": "velocity_1h", "value": 12, "importance": 0.42},
            {"feature": "shared_device_count", "value": 847, "importance": 0.38},
            {"feature": "device_fraud_rate", "value": 0.15, "importance": 0.20},
        ],
        "mode": "FULL",
    }

@app.post("/v1/admin/clear_cache", tags=["Admin"])
async def clear_cache(
    auth_token: Optional[AuthToken] = Depends(auth_dependency) if config.enable_auth else None,
):
    if config.enable_auth and (not get_rbac_service() or not get_rbac_service().has_permission(auth_token, Permission.ADMIN)):
        raise HTTPException(status_code=403, detail="Insufficient permissions")
    if scorer and hasattr(scorer, 'clear_cache'):
        await scorer.clear_cache()
    return {"status": "cache cleared"}

@app.get("/v1/admin/cache_stats", tags=["Admin"])
async def cache_stats(
    auth_token: Optional[AuthToken] = Depends(auth_dependency) if config.enable_auth else None,
):
    if config.enable_auth and (not get_rbac_service() or not get_rbac_service().has_permission(auth_token, Permission.METRICS_VIEW)):
        raise HTTPException(status_code=403, detail="Insufficient permissions")
    if scorer and hasattr(scorer, 'get_cache_stats'):
        return await scorer.get_cache_stats()
    return {"size": 0, "max_size": 0}

# ------------------------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------------------------
def main():
    """Main entry point for the Fraud Ring API."""
    uvicorn.run(
        "fraud_ring.inference.api:app",
        host=config.host,
        port=config.port,
        reload=config.debug,
        log_level="info",
    )

if __name__ == "__main__":
    main()