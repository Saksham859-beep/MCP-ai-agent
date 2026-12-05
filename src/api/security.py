"""JWT and API-key authentication with role-based access control for FastAPI."""

from __future__ import annotations

import hmac
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from fastapi import Depends, Header, HTTPException, status
from pydantic import BaseModel

from src.core.config import Settings, get_settings


class AuthenticatedUser(BaseModel):
    """Caller identity resolved from JWT Bearer token or X-API-Key."""

    sub: str
    role: str  # "customer" | "approver" | "admin"
    customer_id: str | None = None


def create_access_token(
    *,
    sub: str,
    role: str,
    customer_id: str | None = None,
    settings: Settings | None = None,
    expires_minutes: int = 120,
) -> str:
    """Create a signed HS256 JWT token."""
    cfg = settings or get_settings()
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": sub,
        "role": role,
        "customer_id": customer_id,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expires_minutes)).timestamp()),
    }
    return str(
        jwt.encode(
            payload,
            cfg.jwt_secret.get_secret_value(),
            algorithm=cfg.jwt_algorithm,
        )
    )


def decode_access_token(token: str, settings: Settings | None = None) -> AuthenticatedUser:
    """Decode and validate an HS256 JWT token."""
    cfg = settings or get_settings()
    try:
        decoded = jwt.decode(
            token,
            cfg.jwt_secret.get_secret_value(),
            algorithms=[cfg.jwt_algorithm],
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid bearer token: {exc}",
        ) from exc

    return AuthenticatedUser(
        sub=str(decoded["sub"]),
        role=str(decoded.get("role", "customer")),
        customer_id=decoded.get("customer_id"),
    )


def resolve_user(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> AuthenticatedUser:
    """Authenticate caller via Bearer JWT or X-API-Key header."""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        return decode_access_token(token, settings=settings)

    if x_api_key:
        registry = settings.parsed_api_keys()
        for configured_key, meta in registry.items():
            if hmac.compare_digest(x_api_key, configured_key):
                return AuthenticatedUser(
                    sub=str(meta.get("sub", "api-key-user")),
                    role=str(meta.get("role", "customer")),
                    customer_id=meta.get("customer_id"),
                )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid X-API-Key.",
        )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required (Authorization: Bearer <jwt> or X-API-Key).",
    )


def require_approver(
    user: AuthenticatedUser = Depends(resolve_user),
) -> AuthenticatedUser:
    """Require approver or admin role."""
    if user.role not in {"approver", "admin"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Approver or admin role required.",
        )
    return user
