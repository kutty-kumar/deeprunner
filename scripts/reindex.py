#!/usr/bin/env python
"""Blue-green reindex via an atomic alias swap.

    uv run scripts/reindex.py --to documents_v2

This is the payoff for a rule that has looked like pedantry all the way through: **nothing ever
addresses the index by its concrete name.** Every read and every write goes through the alias
`documents`. Because of that, changing the mapping — a new analyzer, a different HNSW `m`, a
larger vector dimension, a whole new embedding model — is this:

    1. create `documents_v2` with the new mapping          (live traffic untouched)
    2. `_reindex` from v1 -> v2                            (live traffic untouched)
    3. atomically move the alias v1 -> v2                  (one request, zero downtime)
    4. delete v1 once you are happy                        (or keep it as the rollback)

Step 3 is a single `_aliases` call containing both the remove and the add. OpenSearch applies
the whole action list atomically, so there is no instant at which `documents` points at nothing
or at both. A naive "delete alias, create alias" would open exactly that window, and every
search landing in it would 404.

Rollback is the same call with the arguments swapped, which is the property that makes this
safe to run on a Friday.

NOTE on the embedding model: `_reindex` copies the stored vectors verbatim. That is right for a
mapping change (new analyzer, new HNSW parameters) but WRONG for a model change — vectors from
two different models are not comparable and fusing them produces silent nonsense. Changing the
model means re-embedding from Postgres (the system of record), which is what `--from-source`
would do. Flagged rather than silently done: the failure is invisible, so it must not be easy.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time

from opensearchpy import AsyncOpenSearch

from dss.adapters.opensearch.mapping import index_body
from dss.config import get_settings


async def current_index(client: AsyncOpenSearch, alias: str) -> str | None:
    try:
        info = await client.indices.get_alias(name=alias)
    except Exception:
        return None
    return next(iter(info), None)


async def reindex(
    target: str, *, shards: int, replicas: int, delete_old: bool, swap_only: bool
) -> int:
    settings = get_settings()
    client = AsyncOpenSearch(hosts=[settings.opensearch_url], timeout=600)

    try:
        alias = settings.index_alias
        source = await current_index(client, alias)
        if source is None:
            print(f"alias '{alias}' does not exist — nothing to reindex")
            return 1
        if source == target:
            print(f"alias '{alias}' already points at '{target}'")
            return 0

        print(f"blue-green reindex: {source} -> {target}  (alias '{alias}')")

        exists = await client.indices.exists(index=target)

        # `--swap-only` resumes an interrupted run. The copy is the slow part (minutes, on a
        # large index) and it is perfectly safe to have been killed halfway: the alias never
        # moved, so live traffic never noticed. Re-copying from scratch just to swap would be
        # a waste, so we verify the counts and swap. The verification below is what makes
        # resuming safe rather than a leap of faith.
        if swap_only:
            if not exists:
                print(f"  ! --swap-only but {target} does not exist")
                return 1
            print(f"  [skip] --swap-only: reusing the existing {target}")
        else:
            # 1. Build the new index. Live traffic is still served entirely by `source`.
            if exists:
                print(f"  ! {target} already exists; refusing to clobber it")
                print("    (pass --swap-only to reuse it, after checking it is what you want)")
                return 1

            await client.indices.create(
                index=target,
                body=index_body(dimension=settings.embedding_dim, shards=shards, replicas=replicas),
            )
            # refresh_interval=-1 during the copy: nobody is querying `target` yet, so
            # refreshing it once a second is pure waste.
            await client.indices.put_settings(
                index=target, body={"index": {"refresh_interval": "-1"}}
            )
            print(f"  [1/4] created {target}")

            # 2. Copy. Still zero impact on the alias — readers are all on `source`.
            started = time.perf_counter()
            result = await client.reindex(
                body={"source": {"index": source}, "dest": {"index": target}},
                wait_for_completion=True,
                request_timeout=3600,
            )
            copied = result.get("created", 0) + result.get("updated", 0)
            elapsed = time.perf_counter() - started
            print(
                f"  [2/4] copied {copied:,} docs in {elapsed:.0f}s "
                f"({copied / max(elapsed, 1):,.0f}/s)"
            )

            await client.indices.put_settings(
                index=target, body={"index": {"refresh_interval": "1s"}}
            )
        await client.indices.refresh(index=target)

        src_count = (await client.count(index=source))["count"]
        dst_count = (await client.count(index=target))["count"]
        if src_count != dst_count:
            # Do NOT swap onto a short index. Aborting here leaves the alias exactly where it
            # was and costs nothing but a stray index; swapping would silently lose documents.
            print(
                f"  ! count mismatch: {source}={src_count:,} vs {target}={dst_count:,} — ABORTING"
            )
            return 1
        print(f"  [3/4] verified {dst_count:,} docs in both indices")

        # 3. THE SWAP. One request, both actions, applied atomically by OpenSearch. There is no
        #    moment where `documents` resolves to nothing, or to two indices at once.
        await client.indices.update_aliases(
            body={
                "actions": [
                    {"remove": {"index": source, "alias": alias}},
                    {"add": {"index": target, "alias": alias}},
                ]
            }
        )
        print(f"  [4/4] alias '{alias}': {source} -> {target}  (atomic, zero downtime)")

        if delete_old:
            await client.indices.delete(index=source)
            print(f"  deleted {source}")
        else:
            print(f"  kept {source} — roll back with: --to {source}")

        return 0
    finally:
        await client.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--to", required=True, help="target index name, e.g. documents_v2")
    p.add_argument("--shards", type=int, default=3)
    p.add_argument("--replicas", type=int, default=0)
    p.add_argument(
        "--delete-old",
        action="store_true",
        help="delete the old index after the swap. Without this it is kept as the rollback.",
    )
    p.add_argument(
        "--swap-only",
        action="store_true",
        help="reuse an already-copied target index and just do the atomic swap (resume).",
    )
    args = p.parse_args()
    return asyncio.run(
        reindex(
            args.to,
            shards=args.shards,
            replicas=args.replicas,
            delete_old=args.delete_old,
            swap_only=args.swap_only,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
