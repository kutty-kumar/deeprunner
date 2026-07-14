"""The Fuser seam. Two live implementations: RRFFuser, WeightedSumFuser.

Swapping them is `DSS_FUSER=weighted` — an env var, not a refactor. That is the whole
point of putting a seam here (LLD §11).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from dss.domain.models import RankedList


class Fuser(ABC):
    """Combines several ranked lists into one. Pure function — no I/O, no async."""

    @abstractmethod
    def fuse(self, lists: list[RankedList], k: int) -> RankedList:
        """Fuse `lists` into a single ranked list of at most `k` hits."""
        ...

    @property
    @abstractmethod
    def name(self) -> str: ...
