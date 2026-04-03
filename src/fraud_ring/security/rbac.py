# security/rbac.py
# v7 — Role‑based access control (RBAC) for fine‑grained permissions

import logging
from typing import Dict, List, Set, Optional, Any, Callable
from enum import Enum
from functools import wraps

# ------------------------------------------------------------------------------
# Optional: FastAPI integration
# ------------------------------------------------------------------------------

try:
    from fastapi import HTTPException
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    HTTPException = Exception

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.security.auth import AuthToken, Role

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Permission definitions
# ------------------------------------------------------------------------------

class Permission(Enum):
    """Fine‑grained permissions for system resources."""
    # Graph operations
    GRAPH_READ = "graph:read"
    GRAPH_WRITE = "graph:write"
    GRAPH_DELETE = "graph:delete"
    
    # Scoring operations
    SCORE = "score"
    SCORE_DEBUG = "score:debug"        # includes explanation
    
    # Training operations
    TRAIN_START = "train:start"
    TRAIN_STOP = "train:stop"
    TRAIN_VIEW = "train:view"
    
    # Model management
    MODEL_DEPLOY = "model:deploy"
    MODEL_ROLLBACK = "model:rollback"
    MODEL_VIEW = "model:view"
    
    # Metrics / monitoring
    METRICS_VIEW = "metrics:view"
    METRICS_ADMIN = "metrics:admin"
    
    # Audit logs
    AUDIT_VIEW = "audit:view"
    AUDIT_EXPORT = "audit:export"
    
    # Admin
    ADMIN = "admin"

# ------------------------------------------------------------------------------
# Role to permissions mapping
# ------------------------------------------------------------------------------

ROLE_PERMISSIONS: Dict[Role, Set[Permission]] = {
    Role.ADMIN: {p for p in Permission},
    Role.SCORER: {
        Permission.SCORE,
        Permission.GRAPH_READ,
        Permission.MODEL_VIEW,
    },
    Role.INGEST: {
        Permission.GRAPH_WRITE,
    },
    Role.TRAINING: {
        Permission.TRAIN_START,
        Permission.TRAIN_STOP,
        Permission.TRAIN_VIEW,
        Permission.MODEL_VIEW,
        Permission.GRAPH_READ,
    },
    Role.METRICS: {
        Permission.METRICS_VIEW,
    },
    Role.AUDIT: {
        Permission.AUDIT_VIEW,
        Permission.AUDIT_EXPORT,
    },
}

# ------------------------------------------------------------------------------
# RBAC service
# ------------------------------------------------------------------------------

class RBACService:
    """
    Manages role‑to‑permission mappings and checks permissions.
    """

    def __init__(self, role_permissions: Optional[Dict[Role, Set[Permission]]] = None):
        self.role_permissions = role_permissions or ROLE_PERMISSIONS

    def has_permission(self, auth_token: AuthToken, permission: Permission) -> bool:
        """Check if the authenticated user has a given permission."""
        if not auth_token:
            return False
        for role_name in auth_token.roles:
            try:
                role = Role(role_name)
                if permission in self.role_permissions.get(role, set()):
                    return True
            except ValueError:
                # Unknown role, ignore
                continue
        return False

    def require_permission(self, permission: Permission):
        """
        Decorator for FastAPI endpoints to require a specific permission.
        """
        def decorator(func: Callable):
            @wraps(func)
            async def wrapper(*args, **kwargs):
                auth_token = kwargs.get("auth_token")
                if not auth_token:
                    # Try to find in args
                    for arg in args:
                        if isinstance(arg, AuthToken):
                            auth_token = arg
                            break
                if not auth_token:
                    if FASTAPI_AVAILABLE:
                        raise HTTPException(status_code=401, detail="Authentication required")
                    else:
                        raise PermissionError("Authentication required")

                if not self.has_permission(auth_token, permission):
                    if FASTAPI_AVAILABLE:
                        raise HTTPException(status_code=403, detail=f"Permission denied: {permission.value}")
                    else:
                        raise PermissionError(f"Permission denied: {permission.value}")

                return await func(*args, **kwargs)
            return wrapper
        return decorator

    def sync_require_permission(self, permission: Permission):
        """
        Synchronous version of decorator for non‑async functions.
        """
        def decorator(func: Callable):
            @wraps(func)
            def wrapper(*args, **kwargs):
                auth_token = kwargs.get("auth_token")
                if not auth_token:
                    for arg in args:
                        if isinstance(arg, AuthToken):
                            auth_token = arg
                            break
                if not auth_token:
                    raise PermissionError("Authentication required")
                if not self.has_permission(auth_token, permission):
                    raise PermissionError(f"Permission denied: {permission.value}")
                return func(*args, **kwargs)
            return wrapper
        return decorator

    def get_user_permissions(self, auth_token: AuthToken) -> Set[Permission]:
        """Return the set of permissions for a user."""
        perms = set()
        for role_name in auth_token.roles:
            try:
                role = Role(role_name)
                perms.update(self.role_permissions.get(role, set()))
            except ValueError:
                continue
        return perms

    def can_perform(self, auth_token: AuthToken, permission: Permission) -> bool:
        """Alias for has_permission."""
        return self.has_permission(auth_token, permission)


# ------------------------------------------------------------------------------
# Singleton instance
# ------------------------------------------------------------------------------

_default_rbac: Optional[RBACService] = None

def get_rbac_service() -> RBACService:
    """Get or create the default RBAC service."""
    global _default_rbac
    if _default_rbac is None:
        _default_rbac = RBACService()
    return _default_rbac

# ------------------------------------------------------------------------------
# Convenience functions for direct use
# ------------------------------------------------------------------------------

def require_permission(permission: Permission):
    """Decorator to require a permission (uses default RBAC service)."""
    return get_rbac_service().require_permission(permission)

def has_permission(auth_token: AuthToken, permission: Permission) -> bool:
    """Check permission using default service."""
    return get_rbac_service().has_permission(auth_token, permission)

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------