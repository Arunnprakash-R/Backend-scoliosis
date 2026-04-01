from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from app.core.config import Settings


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-site")
        response.headers.setdefault("X-Download-Options", "noopen")
        return response


@dataclass
class RateLimitBucket:
    timestamps: Deque[float]


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: ASGIApp, settings: Settings):
        super().__init__(app)
        self.settings = settings
        self._buckets: dict[str, RateLimitBucket] = defaultdict(lambda: RateLimitBucket(deque()))
        self._lock = asyncio.Lock()

    def _client_key(self, request: Request) -> str:
        forwarded_for = request.headers.get("x-forwarded-for")
        if forwarded_for:
            return forwarded_for.split(",")[0].strip()
        client = request.client.host if request.client else "anonymous"
        return client

    async def dispatch(self, request: Request, call_next):
        if request.url.path == "/health":
            return await call_next(request)

        key = f"{self._client_key(request)}:{request.url.path}"
        now = time.monotonic()
        window = self.settings.rate_limit_window_seconds
        limit = self.settings.rate_limit_requests

        async with self._lock:
            bucket = self._buckets[key]
            while bucket.timestamps and now - bucket.timestamps[0] > window:
                bucket.timestamps.popleft()
            if len(bucket.timestamps) >= limit:
                return Response(
                    content='{"detail":"Rate limit exceeded","code":"rate_limited"}',
                    status_code=429,
                    media_type="application/json",
                    headers={"Retry-After": str(window)},
                )
            bucket.timestamps.append(now)

        return await call_next(request)
