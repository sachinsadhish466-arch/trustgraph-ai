"""Sliding-window rate limiter with Redis support and in-memory fallback."""

from collections import defaultdict, deque
import threading
import time

from fastapi import HTTPException, Request, status

from backend.core.config import get_settings


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding window rate limiter."""

    def __init__(self, requests_per_minute: int = 240):
        self.requests_per_minute = requests_per_minute
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._redis_client = None
        settings = get_settings()
        if settings.redis_enabled:
            try:
                import redis

                self._redis_client = redis.from_url(settings.redis_url, decode_responses=True)
                self._redis_client.ping()
            except Exception:
                self._redis_client = None

    def check(self, key: str) -> None:
        now = time.time()
        window_start = now - 60.0

        if self._redis_client is not None:
            try:
                pipe = self._redis_client.pipeline()
                rkey = f"tg:rl:{key}"
                pipe.zremrangebyscore(rkey, 0, window_start)
                pipe.zadd(rkey, {str(now): now})
                pipe.zcard(rkey)
                pipe.expire(rkey, 65)
                _, _, count, _ = pipe.execute()
                if int(count) > self.requests_per_minute:
                    raise HTTPException(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        detail="Rate limit exceeded. Retry after 60 seconds.",
                    )
                return
            except HTTPException:
                raise
            except Exception:
                # Fall through to in-memory bucket if Redis becomes temporarily unreachable
                pass

        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] < window_start:
                bucket.popleft()
            if len(bucket) >= self.requests_per_minute:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Retry after 60 seconds.",
                )
            bucket.append(now)


_limiter: SlidingWindowRateLimiter | None = None


def get_rate_limiter() -> SlidingWindowRateLimiter:
    global _limiter
    if _limiter is None:
        _limiter = SlidingWindowRateLimiter(get_settings().rate_limit_requests_per_minute)
    return _limiter


def reset_rate_limiter(limit_per_minute: int | None = None) -> None:
    global _limiter
    limit = limit_per_minute if limit_per_minute is not None else get_settings().rate_limit_requests_per_minute
    _limiter = SlidingWindowRateLimiter(limit)


def rate_limit_key_from_request(request: Request) -> str:
    client_ip = request.client.host if request.client else "unknown"
    auth = request.headers.get("Authorization", "")
    return f"{client_ip}:{auth[-16:]}" if auth else client_ip
