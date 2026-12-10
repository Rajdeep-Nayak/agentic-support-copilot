"""Signed session tokens (JWT, HS256).

A customer token carries the customer id the agent acts for: the API never takes it from a
request field. A supervisor token either covers everything (role "supervisor" with no sandbox)
or, in the public demo, only one visitor's sandbox, so a visitor approves their own refunds and
nobody else's.

The static X-Supervisor-Key header still works for operators and scripts, and X-Customer-Id
works only when HEADER_AUTH=true (local development and tests)."""

import logging
import secrets
import time
from dataclasses import dataclass
from functools import lru_cache

import jwt

from app.config import get_settings

log = logging.getLogger(__name__)
ALGORITHM = "HS256"


@dataclass(frozen=True)
class Principal:
    role: str  # "customer" | "supervisor"
    subject: str  # customer id for customers; "operator" or "demo" for supervisors
    sandbox: str | None = None  # demo visitor's sandbox; None = unrestricted

    def can_see(self, customer_id: str | None) -> bool:
        if self.role == "customer":
            return customer_id == self.subject
        if self.sandbox is None:
            return True
        return bool(customer_id) and customer_id.startswith(f"{self.sandbox}:")


@lru_cache
def _secret() -> str:
    secret = get_settings().session_secret
    if not secret:
        log.warning("SESSION_SECRET is not set: using a random one, sessions end on restart")
        secret = secrets.token_urlsafe(32)
    return secret


def issue(principal: Principal, ttl_s: int | None = None) -> str:
    now = int(time.time())
    ttl = ttl_s or int(get_settings().session_ttl_hours * 3600)
    claims = {"sub": principal.subject, "role": principal.role, "iat": now, "exp": now + ttl}
    if principal.sandbox:
        claims["sbx"] = principal.sandbox
    return jwt.encode(claims, _secret(), algorithm=ALGORITHM)


class InvalidToken(Exception):
    pass


def verify(token: str) -> Principal:
    try:
        claims = jwt.decode(
            token, _secret(), algorithms=[ALGORITHM], options={"require": ["exp", "sub", "role"]}
        )
    except jwt.PyJWTError as exc:
        raise InvalidToken(str(exc)) from exc
    if claims["role"] not in ("customer", "supervisor"):
        raise InvalidToken("unknown role")
    return Principal(claims["role"], claims["sub"], claims.get("sbx"))
