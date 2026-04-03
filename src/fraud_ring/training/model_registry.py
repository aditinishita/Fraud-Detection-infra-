# training/model_registry.py
# v7 — Model registry for versioning, artifact storage, and deployment promotion

import os
import json
import logging
import shutil
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, asdict
from datetime import datetime
import hashlib

# ------------------------------------------------------------------------------
# Optional imports (boto3 for S3, mlflow for tracking)
# ------------------------------------------------------------------------------

try:
    import boto3
    from botocore.exceptions import ClientError
    S3_AVAILABLE = True
except ImportError:
    S3_AVAILABLE = False
    boto3 = None

try:
    import mlflow
    import mlflow.pytorch
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    mlflow = None

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Model metadata
# ------------------------------------------------------------------------------

@dataclass
class ModelMetadata:
    """Metadata for a model version."""
    version: str
    timestamp: float
    feature_schema_version: str
    training_metrics: Dict[str, float]
    training_config: Dict[str, Any]
    model_path: str
    s3_path: Optional[str] = None
    mlflow_run_id: Optional[str] = None
    deployed: bool = False
    deployment_mode: Optional[str] = None  # FULL, DEGRADED, MINIMAL
    per_mode_auc: Optional[Dict[str, float]] = None

# ------------------------------------------------------------------------------
# ModelRegistry
# ------------------------------------------------------------------------------

class ModelRegistry:
    """
    Manages model versioning, storage (local + S3), and deployment promotion.

    Features:
        - Versioned model storage (semantic versioning)
        - Integration with MLflow for experiment tracking
        - Sync to S3 for remote storage
        - Canary rollout gates (per‑mode AUC checks)
        - Automatic cleanup of old versions
    """

    def __init__(
        self,
        local_storage_dir: str = "/models/versions",
        s3_bucket: Optional[str] = None,
        s3_prefix: str = "models/",
        mlflow_tracking_uri: Optional[str] = None,
        keep_last_n_versions: int = 5,
    ):
        self.local_dir = local_storage_dir
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix.rstrip('/') + '/'
        self.mlflow_uri = mlflow_tracking_uri
        self.keep_last_n = keep_last_n_versions

        # Create local directory
        os.makedirs(self.local_dir, exist_ok=True)

        # Load existing index
        self._index_path = os.path.join(self.local_dir, "index.json")
        self._index = self._load_index()

        # Initialize MLflow if available
        if self.mlflow_uri and MLFLOW_AVAILABLE:
            mlflow.set_tracking_uri(self.mlflow_uri)

        # Initialize S3 client if needed
        self._s3_client = None
        if self.s3_bucket and S3_AVAILABLE:
            self._s3_client = boto3.client('s3')

    def _load_index(self) -> Dict[str, ModelMetadata]:
        """Load the model index from disk."""
        if os.path.exists(self._index_path):
            try:
                with open(self._index_path, 'r') as f:
                    data = json.load(f)
                    return {
                        version: ModelMetadata(**meta)
                        for version, meta in data.items()
                    }
            except Exception as e:
                logger.error(f"Failed to load index: {e}")
        return {}

    def _save_index(self):
        """Save the model index to disk."""
        try:
            with open(self._index_path, 'w') as f:
                json.dump(
                    {v: asdict(meta) for v, meta in self._index.items()},
                    f,
                    indent=2,
                    default=str,
                )
        except Exception as e:
            logger.error(f"Failed to save index: {e}")

    # --------------------------------------------------------------------------
    # Model registration
    # --------------------------------------------------------------------------

    def register_model(
        self,
        model_path: str,
        version: str,
        feature_schema_version: str,
        training_metrics: Dict[str, float],
        training_config: Dict[str, Any],
        per_mode_auc: Optional[Dict[str, float]] = None,
        mlflow_run_id: Optional[str] = None,
    ) -> ModelMetadata:
        """
        Register a new model version.

        Copies the model from the given path to the registry, optionally uploads
        to S3, and updates the index.
        """
        # Validate version format (semantic versioning recommended)
        if not self._validate_version(version):
            raise ValueError(f"Invalid version format: {version}")

        # Check if version already exists
        if version in self._index:
            logger.warning(f"Overwriting existing model version {version}")

        # Create version directory
        version_dir = os.path.join(self.local_dir, version)
        os.makedirs(version_dir, exist_ok=True)

        # Copy model files
        target_path = os.path.join(version_dir, "model.pt")
        if os.path.isdir(model_path):
            # Could be a directory (e.g., TorchScript) – copy recursively
            shutil.copytree(model_path, version_dir, dirs_exist_ok=True)
        else:
            shutil.copy2(model_path, target_path)

        # Also save config and metadata
        config_path = os.path.join(version_dir, "config.json")
        with open(config_path, 'w') as f:
            json.dump({
                "feature_schema_version": feature_schema_version,
                "training_config": training_config,
                "per_mode_auc": per_mode_auc,
            }, f, indent=2)

        # Upload to S3 if configured
        s3_path = None
        if self._s3_client:
            s3_key = f"{self.s3_prefix}{version}/model.pt"
            try:
                self._s3_client.upload_file(target_path, self.s3_bucket, s3_key)
                s3_path = f"s3://{self.s3_bucket}/{s3_key}"
                logger.info(f"Uploaded model to {s3_path}")
            except Exception as e:
                logger.error(f"Failed to upload to S3: {e}")

        # Create metadata
        metadata = ModelMetadata(
            version=version,
            timestamp=datetime.now().timestamp(),
            feature_schema_version=feature_schema_version,
            training_metrics=training_metrics,
            training_config=training_config,
            model_path=target_path,
            s3_path=s3_path,
            mlflow_run_id=mlflow_run_id,
            per_mode_auc=per_mode_auc,
        )
        self._index[version] = metadata
        self._save_index()

        # Cleanup old versions
        self._cleanup_old_versions()

        logger.info(f"Registered model version {version}")
        return metadata

    # --------------------------------------------------------------------------
    # Deployment promotion
    # --------------------------------------------------------------------------

    def promote_to_deployment(
        self,
        version: str,
        mode: str,  # "FULL", "DEGRADED", "MINIMAL", "FALLBACK"
        check_per_mode_auc: bool = True,
    ) -> bool:
        """
        Promote a model version to a specific deployment mode.

        Args:
            version: Model version to promote.
            mode: Deployment mode (FULL/DEGRADED/MINIMAL/FALLBACK).
            check_per_mode_auc: If True, verify that the model's per‑mode AUC
                                meets the minimum thresholds before promotion.

        Returns:
            True if promotion succeeded, False otherwise.
        """
        if version not in self._index:
            logger.error(f"Model version {version} not found in registry")
            return False

        metadata = self._index[version]

        # Per‑mode AUC gate
        if check_per_mode_auc and metadata.per_mode_auc:
            # Define minimum thresholds
            min_auc = {
                "FULL": 0.96,
                "DEGRADED": 0.94,
                "MINIMAL": 0.90,
            }
            # For the mode being promoted, check its AUC if it exists
            if mode in min_auc:
                actual_auc = metadata.per_mode_auc.get(mode, 0.0)
                if actual_auc < min_auc[mode]:
                    logger.error(
                        f"Cannot promote {version} to {mode}: per‑mode AUC {actual_auc:.3f} "
                        f"< {min_auc[mode]}"
                    )
                    return False

        # Update deployment status
        metadata.deployed = True
        metadata.deployment_mode = mode
        self._index[version] = metadata
        self._save_index()

        # Also create a symlink for easy access: /models/current_{mode}.pt
        current_link = os.path.join(os.path.dirname(self.local_dir), f"current_{mode}.pt")
        if os.path.islink(current_link):
            os.unlink(current_link)
        os.symlink(metadata.model_path, current_link)

        logger.info(f"Promoted model version {version} to deployment mode {mode}")
        return True

    def get_deployed_model(self, mode: str) -> Optional[str]:
        """Get the path to the currently deployed model for a given mode."""
        for meta in self._index.values():
            if meta.deployed and meta.deployment_mode == mode:
                return meta.model_path
        return None

    def get_model_version(self, version: str) -> Optional[ModelMetadata]:
        """Retrieve metadata for a specific version."""
        return self._index.get(version)

    def list_versions(self) -> List[str]:
        """Return all registered versions (sorted descending by timestamp)."""
        versions = sorted(
            self._index.values(),
            key=lambda x: x.timestamp,
            reverse=True,
        )
        return [v.version for v in versions]

    # --------------------------------------------------------------------------
    # Canary rollout
    # --------------------------------------------------------------------------

    def canary_rollout(
        self,
        new_version: str,
        steps: List[float] = [0.05, 0.25, 1.0],
        mode: str = "FULL",
        metric_threshold: float = 0.95,
    ) -> bool:
        """
        Perform a canary rollout of a new model version.

        Args:
            new_version: Version to roll out.
            steps: Proportions of traffic to shift (e.g., [0.05, 0.25, 1.0]).
            mode: Deployment mode (FULL/DEGRADED/MINIMAL).
            metric_threshold: Minimum AUC required after each step.

        Returns:
            True if rollout completed successfully, False if any step fails.
        """
        # This is a high-level placeholder; actual implementation would involve
        # orchestrating traffic splitting and monitoring metrics.
        logger.info(f"Starting canary rollout of {new_version} to {mode}")
        current_version = self.get_deployed_model(mode)
        if not current_version:
            logger.warning(f"No current model deployed for {mode}, promoting directly")
            return self.promote_to_deployment(new_version, mode)

        # In a real system, we would:
        # 1. Configure load balancer to send `step` fraction of traffic to new model
        # 2. Monitor metrics (AUC, latency) for the new model on shadow traffic
        # 3. If metrics degrade, rollback
        # 4. Otherwise, increase step
        # For this implementation, we'll just simulate success.

        # Simulate success after each step
        for step in steps:
            logger.info(f"Canary step: {step*100:.0f}% traffic to {new_version}")
            # Check per‑mode AUC if available
            metadata = self._index.get(new_version)
            if metadata and metadata.per_mode_auc:
                auc = metadata.per_mode_auc.get(mode, 0.0)
                if auc < metric_threshold:
                    logger.error(f"Canary failed: {mode} AUC {auc:.3f} < {metric_threshold}")
                    return False
            # Simulate monitoring (sleep)
            import time
            time.sleep(1)

        # Final promotion
        return self.promote_to_deployment(new_version, mode)

    # --------------------------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------------------------

    def _cleanup_old_versions(self):
        """Remove old model versions, keeping only the last N."""
        versions = self.list_versions()
        if len(versions) <= self.keep_last_n:
            return

        to_delete = versions[self.keep_last_n:]
        for version in to_delete:
            self._delete_version(version)

    def _delete_version(self, version: str):
        """Delete a model version from local storage and S3."""
        metadata = self._index.get(version)
        if not metadata:
            return

        # Delete local directory
        version_dir = os.path.join(self.local_dir, version)
        if os.path.exists(version_dir):
            shutil.rmtree(version_dir)

        # Delete from S3
        if self._s3_client and metadata.s3_path:
            s3_key = metadata.s3_path.replace(f"s3://{self.s3_bucket}/", "")
            try:
                self._s3_client.delete_object(Bucket=self.s3_bucket, Key=s3_key)
            except Exception as e:
                logger.error(f"Failed to delete from S3: {e}")

        # Remove from index
        del self._index[version]
        self._save_index()
        logger.info(f"Deleted model version {version}")

    # --------------------------------------------------------------------------
    # Helpers
    # --------------------------------------------------------------------------

    @staticmethod
    def _validate_version(version: str) -> bool:
        """Simple semantic version validation (e.g., 1.0.0, 1.2.3-dev)."""
        import re
        pattern = r'^\d+\.\d+\.\d+(\-[a-zA-Z0-9]+)?$'
        return bool(re.match(pattern, version))

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------