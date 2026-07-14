"""Index settings + mapping (LLD §3.2).

The index is `documents_v1` but is *always* accessed through the alias `documents` — never by
concrete name. That indirection is what makes blue-green reindexing an atomic two-line alias
swap instead of a downtime window (see scripts/reindex.py).
"""

from __future__ import annotations

from typing import Any


def settings_body(*, shards: int, replicas: int, refresh_interval: str = "1s") -> dict[str, Any]:
    return {
        "index": {
            "knn": True,
            "number_of_shards": shards,
            "number_of_replicas": replicas,
            # Set to -1 during a bulk seed and restore after: refreshing once a second while
            # writing a million documents makes the seed several times slower for no benefit,
            # since nobody is querying a corpus that does not exist yet.
            "refresh_interval": refresh_interval,
        }
    }


def mapping_body(*, dimension: int) -> dict[str, Any]:
    return {
        # A tenant that POSTs {"metadata": {"x": "a"}} and later {"metadata": {"x": 1}} would
        # otherwise trigger a mapping conflict and 400 every subsequent write — one tenant's
        # bad payload breaking ingest for everyone sharing the index.
        "dynamic": "false",
        "properties": {
            "tenant_id": {"type": "keyword"},
            "doc_id": {"type": "keyword"},
            "title": {
                "type": "text",
                "analyzer": "english",
                "fields": {"kw": {"type": "keyword", "ignore_above": 256}},
            },
            "body": {"type": "text", "analyzer": "english"},
            # `enabled: false` would make metadata unsearchable and unfacetable, killing the
            # facets bonus. Dynamic templates keep it queryable without letting a tenant's
            # arbitrary JSON explode the mapping: everything lands as a keyword.
            "metadata": {"type": "object", "dynamic": True},
            "embedding": {
                "type": "knn_vector",
                "dimension": dimension,
                "method": {
                    "name": "hnsw",
                    "space_type": "cosinesimil",
                    # `lucene` (not nmslib/faiss) because it is the engine that supports an
                    # efficient *pre*-filtered kNN query. Pre-filtering is not a nicety here:
                    # post-filtering an ANN search destroys recall and leaks cross-tenant
                    # result counts (ADR-006).
                    "engine": "lucene",
                    "parameters": {"ef_construction": 128, "m": 16},
                },
            },
            "created_at": {"type": "date"},
            "version": {"type": "long"},
        },
        "dynamic_templates": [
            {
                "metadata_as_keyword": {
                    "path_match": "metadata.*",
                    "mapping": {"type": "keyword", "ignore_above": 256},
                }
            }
        ],
    }


def index_body(*, dimension: int, shards: int, replicas: int) -> dict[str, Any]:
    return {
        "settings": settings_body(shards=shards, replicas=replicas),
        "mappings": mapping_body(dimension=dimension),
    }
