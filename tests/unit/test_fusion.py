"""Fusion is a pure function, so it gets real unit tests — no containers, no mocks, no I/O.

That testability is one of the three stated reasons for fusing in the application rather than
in the engine (ADR-004). These tests are that argument being cashed in.
"""

from __future__ import annotations

import pytest

from dss.adapters.fusion.rrf import RRFFuser
from dss.adapters.fusion.weighted import WeightedSumFuser
from dss.domain.models import Hit, RankedList


def ranked(retriever: str, *doc_ids: str, scores: list[float] | None = None) -> RankedList:
    hits = [
        Hit(doc_id=d, score=scores[i] if scores else float(len(doc_ids) - i))
        for i, d in enumerate(doc_ids)
    ]
    return RankedList(hits=hits, total=len(hits), retriever=retriever)


class TestRRF:
    def test_score_matches_the_formula(self) -> None:
        """score(d) = Σ 1/(k + rank_i(d)), k=60. Ranks are 1-based."""
        fused = RRFFuser(rank_constant=60).fuse([ranked("bm25", "a", "b")], k=10)

        assert fused.hits[0].doc_id == "a"
        assert fused.hits[0].score == pytest.approx(1 / 61)
        assert fused.hits[1].score == pytest.approx(1 / 62)

    def test_agreement_between_legs_wins(self) -> None:
        """A document both legs rank first beats one that only one leg loves. This is the
        entire point of fusion."""
        lex = ranked("bm25", "agreed", "lex_only")
        vec = ranked("vector", "agreed", "vec_only")

        fused = RRFFuser().fuse([lex, vec], k=10)

        assert fused.hits[0].doc_id == "agreed"
        assert fused.hits[0].score == pytest.approx(1 / 61 + 1 / 61)

    def test_unbounded_bm25_scores_cannot_bully_the_vector_leg(self) -> None:
        """The reason we use RRF at all.

        BM25 scores are unbounded; cosine is bounded to [0, 2]. Under naive score summation a
        BM25 hit scoring 900 would bury a vector hit scoring 0.99 no matter how confident the
        vector leg was. RRF only looks at RANK, so a #1 is a #1 whatever the magnitude.
        """
        lex = ranked("bm25", "loud", scores=[900.0])
        vec = ranked("vector", "quiet", scores=[0.99])

        fused = RRFFuser().fuse([lex, vec], k=10)

        assert fused.hits[0].score == pytest.approx(fused.hits[1].score), (
            "two rank-1 documents must tie under RRF regardless of raw score magnitude"
        )

    def test_ties_break_deterministically(self) -> None:
        """Equal RRF scores are common (both docs at rank 3 of one list). Dict iteration order
        must not decide what the user sees first."""
        lists = [ranked("bm25", "z", "a")]

        first = RRFFuser().fuse(lists, k=10)
        second = RRFFuser().fuse(lists, k=10)

        assert [h.doc_id for h in first.hits] == [h.doc_id for h in second.hits]

    def test_highlights_survive_fusion(self) -> None:
        """Only the lexical leg produces highlights. Naively merging by doc_id can pick the
        vector leg's copy of a hit and silently drop the snippets the UI renders."""
        lex = RankedList(
            hits=[Hit(doc_id="a", score=1.0, highlights=["<em>revenue</em> grew"])],
            retriever="bm25",
        )
        vec = RankedList(hits=[Hit(doc_id="a", score=0.9)], retriever="vector")

        fused = RRFFuser().fuse([lex, vec], k=10)

        assert fused.hits[0].highlights == ["<em>revenue</em> grew"]

    def test_respects_k(self) -> None:
        fused = RRFFuser().fuse([ranked("bm25", "a", "b", "c", "d")], k=2)
        assert len(fused.hits) == 2

    def test_empty_lists_are_safe(self) -> None:
        """The degraded path: the vector leg returns nothing, and fusion must still work."""
        fused = RRFFuser().fuse(
            [ranked("bm25", "a", "b"), RankedList(hits=[], retriever="vector")], k=10
        )
        assert [h.doc_id for h in fused.hits] == ["a", "b"]

    def test_fusing_nothing_at_all_is_safe(self) -> None:
        assert RRFFuser().fuse([], k=10).hits == []

    def test_rank_constant_must_be_valid(self) -> None:
        with pytest.raises(ValueError, match="rank_constant"):
            RRFFuser(rank_constant=0)


class TestWeightedSum:
    def test_weight_shifts_the_winner(self) -> None:
        lex = ranked("bm25", "lexical_pick", scores=[10.0])
        vec = ranked("vector", "vector_pick", scores=[0.9])

        lexical_heavy = WeightedSumFuser(lexical_weight=0.9).fuse([lex, vec], k=5)
        vector_heavy = WeightedSumFuser(lexical_weight=0.1).fuse([lex, vec], k=5)

        assert lexical_heavy.hits[0].doc_id == "lexical_pick"
        assert vector_heavy.hits[0].doc_id == "vector_pick"

    def test_identical_scores_do_not_divide_by_zero(self) -> None:
        """min-max normalisation is 0/0 when every score in a list is equal — which happens on
        any `match_all` browse. This is the fragility RRF avoids by construction."""
        flat = ranked("bm25", "a", "b", "c", scores=[1.0, 1.0, 1.0])
        fused = WeightedSumFuser().fuse([flat], k=5)
        assert len(fused.hits) == 3

    def test_single_hit_list_is_safe(self) -> None:
        fused = WeightedSumFuser().fuse([ranked("bm25", "only", scores=[5.0])], k=5)
        assert fused.hits[0].doc_id == "only"

    def test_weight_must_be_a_fraction(self) -> None:
        with pytest.raises(ValueError, match="lexical_weight"):
            WeightedSumFuser(lexical_weight=1.5)
