"""Redis token bucket, Lua-scripted for atomicity.

Key: `rl:{tenant_id}:{endpoint_class}`. Rate comes from `tenants.rate_limit_rps`, so limits are
policy in the database rather than a constant in the code.

**Fails open.** If Redis is unreachable the request is allowed. A rate limiter that takes down
the API when it dies is worse than no rate limiter — it converts a cache outage into a total
outage. The caller (`api/deps.enforce_rate_limit`) is what implements that policy; this class
just raises and lets it decide.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dss.observability.logging import get_logger

if TYPE_CHECKING:
    from redis.asyncio import Redis

log = get_logger(__name__)

_LUA = (Path(__file__).parent / "token_bucket.lua").read_text()


@dataclass(frozen=True)
class Decision:
    allowed: bool
    remaining: int
    retry_after_s: int


class TokenBucketLimiter:
    def __init__(self, redis: Redis, *, burst_multiplier: int = 2) -> None:
        self._r = redis
        self._burst = burst_multiplier
        # register_script uses EVALSHA and transparently falls back to EVAL on NOSCRIPT, so the
        # script body is not shipped on every single request.
        self._script = redis.register_script(_LUA)

    async def check(
        self, *, tenant_id: str, endpoint_class: str, rate_rps: int, cost: int = 1
    ) -> Decision:
        key = f"rl:{tenant_id}:{endpoint_class}"
        # Burst capacity above the steady rate: real traffic is bursty, and a bucket with
        # capacity == rate throttles a client that is well within its average allowance.
        capacity = max(1, rate_rps * self._burst)

        # The clock comes from the caller, not from Redis. `TIME` inside a Lua script is
        # non-deterministic and was historically rejected in scripts for replication reasons;
        # passing `now` in keeps the script pure and replica-safe.
        result: list[Any] = await self._script(
            keys=[key],
            args=[rate_rps, capacity, time.time(), cost],
        )

        allowed = bool(int(result[0]))
        remaining = int(float(result[1]))
        retry_after = max(1, int(result[2])) if not allowed else 0

        return Decision(allowed=allowed, remaining=remaining, retry_after_s=retry_after)
