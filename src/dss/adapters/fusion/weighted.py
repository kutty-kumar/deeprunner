"""WeightedSumFuser — the second Fuser implementation.

It exists for two reasons:

1. It makes `Fuser` a real seam rather than a guess. An interface with one implementation is a
   hypothesis about the future; with two, it is a design decision you can test. `DSS_FUSER=rrf|
   weighted` swaps them with no code change.

2. It is the honest baseline RRF is measured against. `bench/relevance.py` runs both, so the
   claim "RRF is better" is a number in a table rather than an assertion in a design doc.

It normalises per-list with min-max before weighting, because the raw scores are on
incomparable scales (see rrf.py). That normalisation is exactly the fragile step RRF avoids:
min-max is sensitive to a single outlier at the top of a list, and the normalised score of a
document depends on *which other documents came back*, which is not a property you want in a
ranking function. Shipped as a comparison point, not as a recommendation.
"""

from __future__ import annotations

from collections import defaultdict

from dss.domain.models import Hit, RankedList
from dss.interfaces.fuser import Fuser

LEXICAL = "bm25"


class WeightedSumFuser(Fuser):
    def __init__(self, lexical_weight: float = 0.5) -> None:
        if not 0.0 <= lexical_weight <= 1.0:
            raise ValueError("lexical_weight must be in [0, 1]")
        self.lexical_weight = lexical_weight

    @property
    def name(self) -> str:
        return "weighted"

    def fuse(self, lists: list[RankedList], k: int) -> RankedList:
        scores: dict[str, float] = defaultdict(float)
        best: dict[str, Hit] = {}

        for rl in lists:
            weight = self.lexical_weight if rl.retriever == LEXICAL else 1.0 - self.lexical_weight
            for hit, norm in zip(rl.hits, _min_max(rl), strict=True):
                scores[hit.doc_id] += weight * norm
                existing = best.get(hit.doc_id)
                if existing is None or (not existing.highlights and hit.highlights):
                    best[hit.doc_id] = hit

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        hits = [best[doc_id].model_copy(update={"score": score}) for doc_id, score in ranked]
        total = max((rl.total for rl in lists), default=0)
        return RankedList(hits=hits, total=total, retriever="weighted")


def _min_max(rl: RankedList) -> list[float]:
    if not rl.hits:
        return []
    scores = [h.score for h in rl.hits]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        # Every score identical (a match_all browse, or a single hit). Min-max is undefined
        # here — 0/0 — so treat them as equally relevant rather than dividing by zero.
        return [1.0] * len(scores)
    return [(s - lo) / (hi - lo) for s in scores]
