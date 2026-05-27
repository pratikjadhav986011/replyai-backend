"""Lightweight request logging middleware.

Logs every incoming request with method, path, status, and elapsed time.
Stack traces from inside route handlers already log via FastAPI's default
exception handler — this just makes successes / 4xx visible too.
"""
from __future__ import annotations

import logging
import time
from typing import Awaitable, Callable

from fastapi import Request, Response

logger = logging.getLogger("replyai")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


async def log_requests(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    start = time.perf_counter()
    method = request.method
    path = request.url.path
    origin = request.headers.get("origin", "-")
    try:
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info("%s %s → %d (%.0fms) origin=%s", method, path, response.status_code, elapsed_ms, origin)
        return response
    except Exception:
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.exception("%s %s → CRASHED (%.0fms) origin=%s", method, path, elapsed_ms, origin)
        raise
