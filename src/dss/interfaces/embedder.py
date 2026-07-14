"""The Embedder seam. FastEmbedEmbedder (prod) + FakeEmbedder (tests).

FakeEmbedder returns deterministic vectors, which is what makes relevance tests
reproducible — a real model would make assertions flap on a version bump.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class Embedder(ABC):
    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a *batch*. Batching is the design, not an optimisation: per-document calls
        make 1M docs take hours; batches of 256 make it minutes (LLD §7)."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @property
    @abstractmethod
    def healthy(self) -> bool:
        """False when the circuit breaker is open. Drives `X-Degraded: vector` and the
        `embedder` entry in /health/ready — which reports 200-degraded, not 503."""
        ...
