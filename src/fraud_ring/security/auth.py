# security/auth.py
# v7 — Authentication and authorization for API endpoints (JWT, API keys, RBAC)

import os
import time
import jwt
import hashlib
import secrets
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from enum import Enum
from functools import wraps

# ------------------------------------------------------------------------------
# Optional: FastAPI integration (if available)
# ------------------------------------------------------------------------------

try:
    from fastapi import HTTPException, Depends, Request
    from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    HTTPBearer = object
    HTTPAuthorizationCredentials = object
    Depends = lambda x: x

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.security.encryption import hash_for_index, get_encryption_service
from fraud_ring.sre.metrics import auth_requests_total, auth_failures_total

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

class AuthConfig:
    """Authentication configuration."""
    def __init__(
        self,
        jwt_secret: Optional[str] = None,
        jwt_algorithm: str = "HS256",
        jwt_expiry_seconds: int = 3600,
        api_key_header: str = "X-API-Key",
        api_keys: Optional[Dict[str, List[str]]] = None,  # api_key -> roles
        enable_api_keys: bool = True,
        enable_jwt: bool = True,
    ):
        self.jwt_secret = jwt_secret or os.environ.get("JWT_SECRET", secrets.token_hex(32))
        self.jwt_algorithm = jwt_algorithm
        self.jwt_expiry_seconds = jwt_expiry_seconds
        self.api_key_header = api_key_header
        self.api_keys = api_keys or {}
        self.enable_api_keys = enable_api_keys
        self.enable_jwt = enable_jwt

# ------------------------------------------------------------------------------
# Roles enumeration
# ------------------------------------------------------------------------------

class Role(Enum):
    """Authorization roles."""
    ADMIN = "admin"
    SCORER = "scorer"           # Can call /v1/score
    INGEST = "ingest"           # Can publish raw events
    TRAINING = "training"       # Can start training jobs
    METRICS = "metrics"         # Can view metrics
    AUDIT = "audit"             # Can view audit logs

# ------------------------------------------------------------------------------
# Token payload
# ------------------------------------------------------------------------------

@dataclass
class AuthToken:
    """Decoded authentication token."""
    user_id: str
    roles: List[str]
    expires: float
    token_type: str  # "jwt" or "api_key"

# ------------------------------------------------------------------------------
# Authentication service
# ------------------------------------------------------------------------------

class AuthService:
    """
    Handles JWT generation/validation and API key authentication.
    """

    def __init__(self, config: Optional[AuthConfig] = None):
        self.config = config or AuthConfig()
        self._api_key_roles = self.config.api_keys

    def generate_jwt(self, user_id: str, roles: List[str]) -> str:
        """Generate a JWT token for a user."""
        payload = {
            "sub": user_id,
            "roles": roles,
            "exp": time.time() + self.config.jwt_expiry_seconds,
            "iat": time.time(),
        }
        token = jwt.encode(
            payload,
            self.config.jwt_secret,
            algorithm=self.config.jwt_algorithm
        )
        return token

    def verify_jwt(self, token: str) -> Optional[AuthToken]:
        """Verify and decode a JWT token."""
        try:
            payload = jwt.decode(
                token,
                self.config.jwt_secret,
                algorithms=[self.config.jwt_algorithm]
            )
            return AuthToken(
                user_id=payload["sub"],
                roles=payload.get("roles", []),
                expires=payload["exp"],
                token_type="jwt"
            )
        except jwt.ExpiredSignatureError:
            logger.warning("JWT token expired")
            return None
        except jwt.InvalidTokenError as e:
            logger.warning(f"Invalid JWT token: {e}")
            return None

    def verify_api_key(self, api_key: str) -> Optional[AuthToken]:
        """Verify an API key and return associated roles."""
        if api_key not in self._api_key_roles:
            return None
        roles = self._api_key_roles[api_key]
        # API keys don't have a user_id; use a synthetic one
        user_id = f"api:{hashlib.sha256(api_key.encode()).hexdigest()[:16]}"
        return AuthToken(
            user_id=user_id,
            roles=roles,
            expires=float("inf"),
            token_type="api_key"
        )

    def authenticate(self, token: str, token_type: str = "auto") -> Optional[AuthToken]:
        """
        Authenticate using JWT or API key.
        If token_type="auto", try both.
        """
        if token_type == "jwt" or (token_type == "auto" and self.config.enable_jwt):
            auth = self.verify_jwt(token)
            if auth:
                return auth
        if token_type == "api_key" or (token_type == "auto" and self.config.enable_api_keys):
            auth = self.verify_api_key(token)
            if auth:
                return auth
        return None

# ------------------------------------------------------------------------------
# FastAPI dependency for authentication
# ------------------------------------------------------------------------------

class AuthDependency(HTTPBearer):
    """FastAPI dependency to extract and validate the token from Authorization header."""
    def __init__(self, auth_service: AuthService, auto_error: bool = True):
        super().__init__(auto_error=auto_error)
        self.auth_service = auth_service

    async def __call__(self, request: Request) -> Optional[AuthToken]:
        # First try Bearer token (JWT)
        credentials: Optional[HTTPAuthorizationCredentials] = await super().__call__(request)
        if credentials:
            token = credentials.credentials
            auth_token = self.auth_service.authenticate(token, token_type="jwt")
            if auth_token:
                return auth_token
            # If JWT fails, maybe fallback to API key in header? We'll try API key separately.

        # Fallback: API key in custom header
        api_key = request.headers.get(self.auth_service.config.api_key_header)
        if api_key:
            auth_token = self.auth_service.authenticate(api_key, token_type="api_key")
            if auth_token:
                return auth_token

        # If auto_error, raise 401
        if self.auto_error:
            raise HTTPException(status_code=401, detail="Not authenticated")
        return None

# ------------------------------------------------------------------------------
# Role-based authorization
# ------------------------------------------------------------------------------

def require_roles(required_roles: List[Role]):
    """
    Decorator to enforce role-based access control on FastAPI endpoints.
    Requires that the endpoint has a dependency that returns AuthToken.
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Extract the auth_token from kwargs (injected by FastAPI)
            auth_token = kwargs.get("auth_token")
            if not auth_token:
                # Try to find it in args
                for arg in args:
                    if isinstance(arg, AuthToken):
                        auth_token = arg
                        break
            if not auth_token:
                raise HTTPException(status_code=401, detail="Authentication required")

            # Check if any of the user's roles match the required roles
            user_roles = set(auth_token.roles)
            required_set = {r.value for r in required_roles}
            if not user_roles.intersection(required_set):
                raise HTTPException(status_code=403, detail="Insufficient permissions")

            # Update metrics
            auth_requests_total.labels(roles=",".join(user_roles), allowed="true").inc()
            return await func(*args, **kwargs)

        # If using FastAPI, ensure the decorator doesn't break OpenAPI generation
        return wrapper
    return decorator

# ------------------------------------------------------------------------------
# Simple authentication for non-FastAPI contexts (e.g., CLI)
# ------------------------------------------------------------------------------

def authenticate_request(headers: Dict[str, str], auth_service: AuthService) -> Optional[AuthToken]:
    """
    Authenticate a request from plain headers (e.g., in a non-FastAPI worker).
    """
    # Try Bearer token
    auth_header = headers.get("Authorization")
    if auth_header and auth_header.startswith("Bearer "):
        token = auth_header[7:]
        auth = auth_service.authenticate(token, token_type="jwt")
        if auth:
            return auth

    # Try API key header
    api_key = headers.get(auth_service.config.api_key_header)
    if api_key:
        auth = auth_service.authenticate(api_key, token_type="api_key")
        if auth:
            return auth

    return None

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------