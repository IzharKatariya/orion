import time
from collections import defaultdict
from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware

class RateLimiterMiddleware(BaseHTTPMiddleware):

    RPM = 100

    def __init__(self, app):
        super().__init__(app)
        self._buckets: dict = defaultdict(
            lambda: {"tokens": self.RPM, "last": time.time()}
        )

    async def dispatch(self, request: Request, call_next):
        ip = request.client.host
        b = self._buckets[ip]
        now = time.time()
        b["tokens"] = min(self.RPM, b["tokens"] + (now - b["last"]) * (self.RPM / 60))
        b["last"] = now
        if b["tokens"] < 1:
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        b["tokens"] -= 1
        return await call_next(request)
