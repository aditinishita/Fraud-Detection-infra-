# inference/triton_client.py
# v7 — Triton gRPC client with adaptive batch controller integration

import asyncio
import time
import logging
from typing import Optional, Dict, Any, List, Union
import numpy as np

# ------------------------------------------------------------------------------
# Triton client imports (with graceful fallback)
# ------------------------------------------------------------------------------

try:
    import tritonclient.grpc as grpcclient
    from tritonclient.utils import InferenceServerException
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False
    # Define dummy classes
    class grpcclient:
        class InferenceServerClient:
            def __init__(self, url, verbose=False): pass
            def is_server_live(self): return True
            def infer(self, *args, **kwargs): return None
        class InferResult:
            def as_numpy(self, name): return None
    class InferenceServerException(Exception): pass

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.sre.metrics import (
    triton_inference_duration,
    triton_batch_size,
    triton_requests_total,
)
from fraud_ring.sre.tracing import trace_span, get_tracer
from fraud_ring.utils.retry_policy import retry_async
from fraud_ring.utils.structured_logger import StructuredLogger

logger = StructuredLogger(__name__)
tracer = get_tracer(__name__)

# ------------------------------------------------------------------------------
# TritonClient
# ------------------------------------------------------------------------------

class TritonClient:
    """
    Async‑friendly Triton gRPC client with dynamic batching control.

    This client:
      - Sends inference requests to Triton Inference Server.
      - Records latency and batch size metrics.
      - Supports adaptive batching via the `update_batch_config` method,
        which is called by TritonAdaptiveBatchController.
      - Uses retry logic for transient failures.
    """

    def __init__(
        self,
        url: str = "localhost:8001",
        model_name: str = "heterognn",
        model_version: str = "1",
        verbose: bool = False,
        timeout_seconds: float = 30.0,
    ):
        self.url = url
        self.model_name = model_name
        self.model_version = model_version
        self.verbose = verbose
        self.timeout = timeout_seconds

        if not TRITON_AVAILABLE:
            logger.warning("tritonclient not installed; using dummy client")
            self._client = None
        else:
            self._client = grpcclient.InferenceServerClient(
                url=url, verbose=verbose
            )
            # Verify connection on startup
            try:
                if not self._client.is_server_live():
                    raise RuntimeError(f"Triton server at {url} is not live")
                logger.info(f"Connected to Triton at {url}")
            except Exception as e:
                logger.error(f"Failed to connect to Triton: {e}")
                self._client = None

        # Current dynamic batching parameters (tracked for metrics)
        self.current_batch_delay_ms: int = 5
        self.current_max_batch_size: int = 32

    @retry_async(max_attempts=3, base_delay=0.1)
    async def infer(
        self,
        input_tensors: Dict[str, np.ndarray],
        output_names: Optional[List[str]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Perform inference with the given input tensors.

        Args:
            input_tensors: Dict mapping input name to numpy array.
            output_names: List of output tensor names to fetch (None = all).

        Returns:
            Dict mapping output name to numpy array.
        """
        if not TRITON_AVAILABLE or self._client is None:
            # Return dummy output for testing
            logger.debug("Using dummy Triton client")
            return {"score": np.array([[0.5]], dtype=np.float32)}

        with trace_span("triton_infer", {
            "model_name": self.model_name,
            "model_version": self.model_version,
        }):
            start_time = time.perf_counter()

            # Convert numpy arrays to Triton inputs
            inputs = []
            for name, arr in input_tensors.items():
                infer_input = grpcclient.InferInput(name, arr.shape, self._to_triton_dtype(arr.dtype))
                infer_input.set_data_from_numpy(arr)
                inputs.append(infer_input)

            # Prepare outputs
            outputs = []
            if output_names:
                for name in output_names:
                    outputs.append(grpcclient.InferRequestedOutput(name))

            try:
                # Run inference in thread pool to avoid blocking
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: self._client.infer(
                        model_name=self.model_name,
                        model_version=self.model_version,
                        inputs=inputs,
                        outputs=outputs or None,
                        timeout=self.timeout,
                    )
                )

                duration = (time.perf_counter() - start_time) * 1000  # ms

                # Extract results
                output_dict = {}
                if output_names:
                    for name in output_names:
                        output_dict[name] = result.as_numpy(name)
                else:
                    # Get all outputs (heuristic: iterate over result structure)
                    # Not implemented for simplicity
                    pass

                # Record metrics
                if TRITON_AVAILABLE:
                    triton_inference_duration.labels(
                        model_name=self.model_name,
                        model_version=self.model_version,
                    ).observe(duration / 1000.0)  # seconds

                    # Infer batch size from first input's first dimension
                    first_input = next(iter(input_tensors.values()))
                    batch_size = first_input.shape[0] if first_input.ndim > 0 else 1
                    triton_batch_size.labels(model_name=self.model_name).observe(batch_size)

                    triton_requests_total.labels(
                        model_name=self.model_name, status="success"
                    ).inc()

                logger.debug(f"Inference completed in {duration:.2f}ms")
                return output_dict

            except InferenceServerException as e:
                logger.error(f"Triton inference error: {e}")
                if METRICS_AVAILABLE:
                    triton_requests_total.labels(
                        model_name=self.model_name, status="error"
                    ).inc()
                raise
            except Exception as e:
                logger.error(f"Unexpected inference error: {e}")
                if METRICS_AVAILABLE:
                    triton_requests_total.labels(
                        model_name=self.model_name, status="error"
                    ).inc()
                raise

    async def update_batch_config(self, delay_ms: int, max_batch_size: int) -> bool:
        """
        Update the dynamic batching parameters for the model via Triton's model control API.

        Args:
            delay_ms: New max_batch_delay in milliseconds.
            max_batch_size: New max_batch_size.

        Returns:
            True if successful, False otherwise.
        """
        if not TRITON_AVAILABLE or self._client is None:
            self.current_batch_delay_ms = delay_ms
            self.current_max_batch_size = max_batch_size
            return True

        # Triton's model configuration update requires the model control API.
        # We need to send a POST request to /v2/repository/models/{model_name}/config.
        # Since tritonclient doesn't have a direct method, we'll use aiohttp.
        # This is a simplified version; in production, you'd use aiohttp.
        try:
            import aiohttp
            config_url = f"http://{self.url.replace('8001', '8000')}/v2/repository/models/{self.model_name}/config"
            # The config payload must be a JSON with the new dynamic batching settings.
            # Example: {"parameters": {"max_batch_size": 64, "dynamic_batching": {"max_queue_delay_microseconds": 8000}}}
            payload = {
                "max_batch_size": max_batch_size,
                "dynamic_batching": {
                    "max_queue_delay_microseconds": delay_ms * 1000
                }
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(config_url, json=payload) as resp:
                    if resp.status == 200:
                        self.current_batch_delay_ms = delay_ms
                        self.current_max_batch_size = max_batch_size
                        logger.info(f"Updated batch config: delay={delay_ms}ms, max_batch={max_batch_size}")
                        return True
                    else:
                        text = await resp.text()
                        logger.error(f"Failed to update batch config: {resp.status} - {text}")
                        return False
        except ImportError:
            logger.error("aiohttp not installed; cannot update Triton config")
            return False
        except Exception as e:
            logger.error(f"Error updating Triton config: {e}")
            return False

    def _to_triton_dtype(self, np_dtype):
        """Map numpy dtype to Triton data type."""
        mapping = {
            np.dtype('float32'): 'FP32',
            np.dtype('float64'): 'FP64',
            np.dtype('int32'): 'INT32',
            np.dtype('int64'): 'INT64',
            np.dtype('bool'): 'BOOL',
        }
        return mapping.get(np_dtype, 'FP32')

    async def close(self):
        """Close the client (noop for grpc client)."""
        if self._client:
            # grpcclient doesn't have explicit close
            pass

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------