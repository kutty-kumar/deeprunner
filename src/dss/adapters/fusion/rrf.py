"""Reciprocal Rank Fusion. A pure function — no I/O, no async, no clients. Unit-testable.

    score(d) = Σ_i  1 / (k + rank_i(d))

RRF is *rank*-based, and that is the entire argument for it. BM25 scores are unbounded and
corpus-dependent (they drift with IDF as documents are added); cosine similarity is bounded to
[0, 2]. Adding them naively lets BM25 bully the vector signal into irrelevance — a BM25 score
of 18 against a cosine score of 0.7 is not a close contest. Normalising the two would mean
picking a normalisation, which means picking a tuning constant per corpus, which means it
breaks the day the corpus changes.

RRF sidesteps all of it: a document ranked #1 by either leg contributes 1/(60+1) regardless of
whether the leg thought it scored 0.9 or 900.

k=60 is from the original Cormack et al. (2009) paper and is the value the entire industry has
converged on. It is large enough that the difference between rank 1 and rank 2 (1/61 vs 1/62)
is small, which makes the fusion robust to a leg being slightly wrong at the top — which is
exactly the failure mode you want to be robust to.
"""

from __future__ import annotations

from collections import defaultdict

from dss.domain.models import Hit, RankedList
from dss.interfaces.fuser import Fuser


class RRFFuser(Fuser):
    def __init__(self, rank_constant: int = 60) -> None:
        if rank_constant < 1:
            raise ValueError("rank_constant must be >= 1")
        self.k = rank_constant

    @property
    def name(self) -> str:
        return "rrf"

    def fuse(self, lists: list[RankedList], k: int) -> RankedList:
        scores: dict[str, float] = defaultdict(float)
        # Keep the richest version of each hit: only the lexical leg carries highlights, and
        # only whichever leg ranked a doc carries its `sort` key. Merging by doc_id would
        # otherwise silently drop the snippets the UI renders.
        best: dict[str, Hit] = {}

        for rl in lists:
            for rank, hit in enumerate(rl.hits, start=1):
                scores[hit.doc_id] += 1.0 / (self.k + rank)
                existing = best.get(hit.doc_id)
                if existing is None or (not existing.highlights and hit.highlights):
                    best[hit.doc_id] = hit

        # Tiebreak on doc_id so the order is total and deterministic. Two documents can easily
        # earn identical RRF scores (e.g. both appear at rank 3 of one list and nowhere in the
        # other), and dict iteration order must not decide which one the user sees first.
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]

        hits = [best[doc_id].model_copy(update={"score": score}) for doc_id, score in ranked]

        # The union, capped at 10k like the underlying legs. Neither leg's `total` alone is
        # right: they overlap, and summing them would double-count.
        total = max((rl.total for rl in lists), default=0)
        return RankedList(hits=hits, total=total, retriever="rrf")
