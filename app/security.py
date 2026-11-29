"""API protection: admin key for write endpoints and a per-IP rate limit for expensive ones."""
from __future__ import annotations

import secrets
import time
from collections import deque
from threading import Lock
from urllib.parse import urlparse

from fastapi import HTTPException, Request

from .config import settings

LOOPBACK = {"127.0.0.1", "::1"}
MAX_CLIENTS = 10_000


def client_ip(request: Request) -> str:
    if settings.trust_proxy:
        # The last hop is written by our own proxy; earlier ones can be forged by the client
        hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
        if hops:
            return hops[-1]
    return request.client.host if request.client else "unknown"


def require_admin(request: Request) -> None:
    if settings.admin_api_key:
        given = request.headers.get("x-api-key", "")
        if not secrets.compare_digest(given.encode(), settings.admin_api_key.encode()):
            raise HTTPException(401, "Invalid or missing X-API-Key")
        return
    # No key configured: only direct requests from this computer
    forwarded = "x-forwarded-for" in request.headers or "forwarded" in request.headers
    if settings.trust_proxy or forwarded or client_ip(request) not in LOOPBACK:
        raise HTTPException(403, "Set ADMIN_API_KEY to use this endpoint remotely")
    # A web page open in the browser must not be able to call it, nor a rebound DNS name
    host = urlparse(f"//{request.headers.get('host', '')}").hostname
    origin = request.headers.get("origin")
    if host not in LOOPBACK | {"localhost"} or (origin and urlparse(origin).netloc != request.headers.get("host")):
        raise HTTPException(403, "Cross-origin request refused")


class RateLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()

    def check(self, key: str, limit: int, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            if len(self._hits) > MAX_CLIENTS:
                self._hits = {k: v for k, v in self._hits.items() if v and now - v[-1] < 60}
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] >= 60:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(429, "Too many requests, try again in a minute",
                                    headers={"Retry-After": str(int(60 - (now - q[0])) + 1)})
            q.append(now)


limiter = RateLimiter()


def rate_limit(request: Request) -> None:
    if settings.rate_limit_per_minute > 0:
        limiter.check(client_ip(request), settings.rate_limit_per_minute)
