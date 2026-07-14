"""FakeEmbedder — deterministic vectors, for tests.

Deterministic is the whole point: a relevance assertion written against a real model would
flap the moment the model version moves. Here, the same text always produces the same vector,
so `test_hybrid_beats_bm25` either holds or genuinely broke.

The vectors are not *meaningful* — they encode lexical overlap, not semantics — but they are
consistent, normalised, and cosine-comparable, which is everything a contract test needs.
"""

from __future__ import annotations

import hashlib
import math
import re

from dss.domain.errors import EmbeddingError
from dss.interfaces.embedder import Embedder

_TOKEN = re.compile(r"[a-z0-9]+")


class FakeEmbedder(Embedder):
    def __init__(self, dimension: int = 384, *, fail: bool = False) -> None:
        self._dimension = dimension
        # Lets a test simulate the embedder being down and assert we degrade to lexical-only
        # with a 200 rather than failing the request.
        self.fail = fail
        self.calls: list[list[str]] = []

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def healthy(self) -> bool:
        return not self.fail

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise EmbeddingError("FakeEmbedder configured to fail")
        self.calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        """A hashed bag-of-words projection. Documents sharing words land near each other in
        cosine space, which gives the vector leg something real (if crude) to rank on."""
        vec = [0.0] * self._dimension
        tokens = _TOKEN.findall(text.lower()) or ["\x00empty"]

        for token in tokens:
            digest = hashlib.sha256(token.encode()).digest()
            # Two independent slots per token, so a single collision cannot dominate a vector.
            for offset in (0, 4):
                slot = int.from_bytes(digest[offset : offset + 4], "big") % self._dimension
                sign = 1.0 if digest[offset + 8] & 1 else -1.0
                vec[slot] += sign

        # L2-normalise: cosine similarity is only meaningful on unit vectors, and OpenSearch's
        # `cosinesimil` space assumes it.
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]
