# training/drift_detection.py
# v7 — Detects feature and concept drift in the fraud detection pipeline

import time
import logging
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import deque
import asyncio

# ------------------------------------------------------------------------------
# Statistical tests (scipy optional)
# ------------------------------------------------------------------------------

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    stats = None

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.features.store import FeatureStore
from fraud_ring.sre.metrics import drift_detected, drift_statistic
from fraud_ring.sre.tracing import trace_span, get_tracer

logger = logging.getLogger(__name__)
tracer = get_tracer(__name__)

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

@dataclass
class DriftDetectionConfig:
    """Configuration for drift detection."""
    # Feature drift detection
    feature_window_size: int = 10000          # number of samples in reference window
    feature_slide_size: int = 1000            # number of samples to slide
    feature_statistic: str = "ks"             # "ks" (Kolmogorov-Smirnov) or "psi" (Population Stability Index)
    feature_threshold: float = 0.05           # p-value threshold for KS, or PSI > 0.1 is moderate drift

    # Concept drift detection (model performance)
    concept_window_size: int = 1000
    concept_alert_threshold: float = 0.05     # AUC drop threshold

    # Monitoring interval (seconds)
    monitor_interval: int = 3600              # 1 hour

    # Which features to monitor (None = all numeric features)
    monitored_features: Optional[List[str]] = None

# ------------------------------------------------------------------------------
# DriftDetector base class
# ------------------------------------------------------------------------------

class DriftDetector:
    """Base class for drift detectors."""
    pass

# ------------------------------------------------------------------------------
# FeatureDriftDetector
# ------------------------------------------------------------------------------

class FeatureDriftDetector(DriftDetector):
    """
    Detects drift in feature distributions over time.

    Maintains a reference window of feature values (collected during training)
    and compares new observations using statistical tests (KS test or PSI).
    """

    def __init__(
        self,
        feature_store: FeatureStore,
        config: Optional[DriftDetectionConfig] = None,
    ):
        self.feature_store = feature_store
        self.config = config or DriftDetectionConfig()

        # Reference distribution: for each feature, store list of values
        self.reference: Dict[str, List[float]] = {}
        # Current sliding window: for each feature, store values
        self.current_window: Dict[str, deque] = {}
        self.current_size: int = 0

        # Feature names to monitor (all numeric features from descriptors)
        self._init_feature_list()

    def _init_feature_list(self):
        """Initialize the list of features to monitor."""
        if self.config.monitored_features:
            self.feature_names = self.config.monitored_features
        else:
            # Extract all numeric features from feature descriptors
            self.feature_names = []
            for node_type, desc in self.feature_store.descriptors.items():
                for feat_name in desc.feature_names:
                    # Skip mode_id (it's categorical)
                    if feat_name != "mode_id":
                        self.feature_names.append(f"{node_type}_{feat_name}")

    def set_reference(self, samples: Dict[str, np.ndarray]) -> None:
        """
        Set the reference distribution from training data.

        Args:
            samples: Dict mapping feature name to array of values.
        """
        for feat_name, values in samples.items():
            if feat_name not in self.feature_names:
                continue
            self.reference[feat_name] = values.tolist()
        logger.info(f"Reference set for {len(self.reference)} features")

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Update the current window with a batch of new samples.

        Args:
            batch: Dict mapping feature name to array of values (same shape as reference).

        Returns:
            Dict of drift statistics (p-values or PSI) for each feature.
        """
        # Initialize windows if needed
        if not self.current_window:
            for feat_name in self.feature_names:
                self.current_window[feat_name] = deque(maxlen=self.config.feature_window_size)

        # Add samples
        for feat_name, values in batch.items():
            if feat_name not in self.feature_names:
                continue
            window = self.current_window[feat_name]
            for v in values:
                window.append(v)
            self.current_size = len(window)

        # Compute drift if we have enough samples
        if self.current_size >= self.config.feature_window_size:
            return self._detect_drift()
        return {}

    def _detect_drift(self) -> Dict[str, float]:
        """Compute drift statistics for all features."""
        results = {}
        for feat_name in self.feature_names:
            if feat_name not in self.reference or feat_name not in self.current_window:
                continue
            ref = np.array(self.reference[feat_name])
            cur = np.array(self.current_window[feat_name])

            if self.config.feature_statistic == "ks":
                if SCIPY_AVAILABLE:
                    _, p_value = stats.ks_2samp(ref, cur)
                    results[feat_name] = p_value
                    drift_statistic.labels(feature=feat_name, stat="ks").set(p_value)
                    if p_value < self.config.feature_threshold:
                        drift_detected.labels(feature=feat_name, type="feature").inc()
                else:
                    logger.warning("scipy not available; KS test disabled")
                    results[feat_name] = 1.0

            elif self.config.feature_statistic == "psi":
                psi = self._compute_psi(ref, cur)
                results[feat_name] = psi
                drift_statistic.labels(feature=feat_name, stat="psi").set(psi)
                if psi > 0.1:  # moderate drift
                    drift_detected.labels(feature=feat_name, type="feature").inc()
            else:
                raise ValueError(f"Unknown statistic: {self.config.feature_statistic}")

        # Reset window after detection (or slide)
        # For simplicity, we'll clear the window and start fresh
        for feat_name in self.current_window:
            # Keep last slide_size samples? Here we just clear.
            # In production, we'd slide by config.feature_slide_size.
            self.current_window[feat_name].clear()
        self.current_size = 0
        return results

    def _compute_psi(self, expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
        """
        Compute Population Stability Index between two distributions.
        """
        # Bin the combined data
        all_vals = np.concatenate([expected, actual])
        bin_edges = np.percentile(all_vals, np.linspace(0, 100, bins + 1))
        bin_edges[-1] += 1e-8  # include max value

        expected_counts, _ = np.histogram(expected, bins=bin_edges)
        actual_counts, _ = np.histogram(actual, bins=bin_edges)

        # Avoid zero division
        expected_counts = expected_counts + 1e-6
        actual_counts = actual_counts + 1e-6

        expected_pct = expected_counts / len(expected)
        actual_pct = actual_counts / len(actual)

        psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
        return psi

# ------------------------------------------------------------------------------
# ConceptDriftDetector (model performance drift)
# ------------------------------------------------------------------------------

class ConceptDriftDetector(DriftDetector):
    """
    Detects concept drift by monitoring model performance metrics (AUC) over time.
    """

    def __init__(self, config: Optional[DriftDetectionConfig] = None):
        self.config = config or DriftDetectionConfig()
        self.metrics_window: deque = deque(maxlen=self.config.concept_window_size)
        self.baseline_auc: Optional[float] = None

    def set_baseline(self, auc: float) -> None:
        """Set the baseline AUC (from validation set)."""
        self.baseline_auc = auc
        logger.info(f"Baseline AUC set to {auc:.4f}")

    def update(self, auc: float) -> bool:
        """
        Add a new AUC measurement (e.g., from a validation batch).

        Returns:
            True if drift is detected, False otherwise.
        """
        self.metrics_window.append(auc)

        if self.baseline_auc is None:
            return False

        # Compute rolling average of recent AUCs
        if len(self.metrics_window) >= 10:
            avg_recent = np.mean(list(self.metrics_window)[-10:])
            if self.baseline_auc - avg_recent > self.config.concept_alert_threshold:
                drift_detected.labels(feature="concept", type="concept").inc()
                logger.warning(f"Concept drift detected: baseline AUC {self.baseline_auc:.4f}, "
                               f"recent avg {avg_recent:.4f}")
                return True
        return False

# ------------------------------------------------------------------------------
# DriftMonitor: background task that periodically runs drift checks
# ------------------------------------------------------------------------------

class DriftMonitor:
    """
    Orchestrates feature and concept drift detection in the background.
    """

    def __init__(
        self,
        feature_detector: Optional[FeatureDriftDetector] = None,
        concept_detector: Optional[ConceptDriftDetector] = None,
        config: Optional[DriftDetectionConfig] = None,
    ):
        self.feature_detector = feature_detector
        self.concept_detector = concept_detector
        self.config = config or DriftDetectionConfig()
        self._running = False
        self._task: Optional[asyncio.Task] = None

    async def start(self):
        """Start background monitoring loop."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._monitor_loop())
        logger.info("DriftMonitor started")

    async def stop(self):
        """Stop monitoring."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("DriftMonitor stopped")

    async def _monitor_loop(self):
        """Periodically run drift checks."""
        while self._running:
            try:
                # Feature drift: need to collect samples. This would normally be fed
                # by the scoring pipeline. We'll assume the feature_detector.update()
                # is called by the scorer on each batch. So we don't run a loop here.
                # Instead, we'll just wait.
                await asyncio.sleep(self.config.monitor_interval)
                # Optionally log stats
                logger.debug("DriftMonitor tick")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"DriftMonitor error: {e}")

    async def record_inference_batch(
        self,
        features: Dict[str, np.ndarray],
        scores: np.ndarray,
        labels: Optional[np.ndarray] = None,
    ):
        """
        Record a batch of inference results for drift detection.
        """
        if self.feature_detector:
            self.feature_detector.update(features)

        if self.concept_detector and labels is not None:
            # Compute AUC for this batch (if we have labels)
            if len(np.unique(labels)) > 1:
                from sklearn.metrics import roc_auc_score
                auc = roc_auc_score(labels, scores)
                self.concept_detector.update(auc)

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------