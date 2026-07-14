#!/usr/bin/env python
"""Developer conveniences: create demo tenants, mint JWTs.

    uv run scripts/dev.py bootstrap          # idempotent; creates acme / globex / whale-co
    uv run scripts/dev.py token acme         # prints a bearer token for tenant `acme`

Tenants live in Postgres because tier and routing_key are *policy*, not identity — promoting
a tenant to `whale` must not require re-issuing anyone's token.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, datetime, timedelta

import jwt
from sqlalchemy import text

from dss.adapters.db.engine import create_engine
from dss.config import get_settings

DEMO_TENANTS = [
    # id,        name,            tier,        routing_key, rps
    ("acme", "Acme Corp", "standard", None, 50),
    ("globex", "Globex Inc", "standard", None, 50),
    # A whale is pinned to its own shards via `routing`, so its traffic cannot drag a small
    # tenant's p95 down with it (ADR-006). This is the noisy-neighbour fix the benchmark shows.
    ("whale-co", "Whale Co", "whale", "whale-co", 500),
]


async def bootstrap() -> None:
    settings = get_settings()
    engine = create_engine(settings.postgres_dsn)
    async with engine.begin() as conn:
        for tid, name, tier, routing, rps in DEMO_TENANTS:
            await conn.execute(
                text(
                    """
                    INSERT INTO tenants (id, name, tier, routing_key, rate_limit_rps)
                    VALUES (:id, :name, :tier, :routing, :rps)
                    ON CONFLICT (id) DO UPDATE
                       SET name = EXCLUDED.name,
                           tier = EXCLUDED.tier,
                           routing_key = EXCLUDED.routing_key,
                           rate_limit_rps = EXCLUDED.rate_limit_rps
                    """
                ),
                {"id": tid, "name": name, "tier": tier, "routing": routing, "rps": rps},
            )
            print(f"  tenant {tid:<10} tier={tier:<8} rps={rps}")
    await engine.dispose()
    print("\nbootstrap complete")


def mint(tenant_id: str, *, ttl_hours: int = 24) -> str:
    settings = get_settings()
    now = datetime.now(UTC)
    claims = {
        "sub": f"user@{tenant_id}",
        "tenant_id": tenant_id,  # the ONLY authoritative source of tenant identity
        "iat": now,
        "exp": now + timedelta(hours=ttl_hours),
    }
    if settings.jwt_audience:
        claims["aud"] = settings.jwt_audience
    return jwt.encode(claims, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bootstrap", help="create the demo tenants (idempotent)")
    tok = sub.add_parser("token", help="mint a JWT for a tenant")
    tok.add_argument("tenant_id")
    tok.add_argument("--ttl-hours", type=int, default=24)

    args = parser.parse_args()
    if args.cmd == "bootstrap":
        asyncio.run(bootstrap())
    elif args.cmd == "token":
        print(mint(args.tenant_id, ttl_hours=args.ttl_hours))
    return 0


if __name__ == "__main__":
    sys.exit(main())
