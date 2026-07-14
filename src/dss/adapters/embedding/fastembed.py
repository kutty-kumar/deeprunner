"""FastEmbedEmbedder — ONNX, CPU, ~50MB.

`fastembed`, NOT `sentence-transformers`: the latter drags in ~2GB of PyTorch, which makes
`docker compose up` a coffee break for whoever is reviewing this. The model is
BAAI/bge-small-en-v1.5 (384 dim), baked into the image at build time so a container start does
not depend on HuggingFace being reachable.

Two things wrap the model:

  * a thread pool — fastembed is synchronous and CPU-bound. Calling it directly on the event
    loop would stall every other in-flight request for the duration of the encode, which in an
    async service is a self-inflicted outage.

  * a circuit breaker — when embedding is slow or broken, search degrades to lexical-only and
    still returns 200 (ADR-005). The breaker is what stops us re-discovering that fact at a
    cost of `timeout_s` on every single request.

A note on pybreaker: its `call_async` is *Tornado*-based, not asyncio (it yields into
`tornado.gen`), so calling it from an asyncio service raises `NameError: name 'gen' is not
defined` when Tornado is absent. It is entirely correct around a **sync** callable, though —
which is what the ONNX encode is. So the breaker guards `_encode` and the whole guarded call
is what gets handed to the executor. That is the shape pybreaker was built for.
"""

from __future__ import annotations

import asyncio
import contextlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pybreaker

from dss.domain.errors import EmbeddingError
from dss.interfaces.embedder import Embedder
from dss.observability.logging import get_logger
from dss.observability.metrics import EMBEDDER_BREAKER_STATE

log = get_logger(__name__)

OPEN = "open"


class _BreakerListener(pybreaker.CircuitBreakerListener):
    def state_change(self, cb: pybreaker.CircuitBreaker, old: Any, new: Any) -> None:
        name = getattr(new, "name", str(new))
        EMBEDDER_BREAKER_STATE.set(1 if name == OPEN else 0)
        log.warning(
            "embedder_breaker_state_change",
            old=getattr(old, "name", str(old)),
            new=name,
        )


class _EmbedTimeoutError(Exception):
    """Raised *through* the breaker so a slow embedder counts as a failing one."""


class FastEmbedEmbedder(Embedder):
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        dimension: int = 384,
        fail_max: int = 3,
        reset_timeout_s: int = 30,
        timeout_s: float = 5.0,
        max_workers: int = 2,
    ) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self._timeout_s = timeout_s
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="embed")
        self._model: Any | None = None
        self._breaker = pybreaker.CircuitBreaker(
            fail_max=fail_max,
            reset_timeout=reset_timeout_s,
            listeners=[_BreakerListener()],
            name="embedder",
        )

    # --- lifecycle ---------------------------------------------------------

    def load(self) -> None:
        """Load the ONNX model eagerly at startup.

        Lazy-loading on first use would put a multi-second model load inside a user-facing p95,
        and specifically inside whichever unlucky request arrived first after a deploy. Fail at
        boot instead, where a failure is loud and nobody is waiting on it.
        """
        from fastembed import TextEmbedding

        log.info("embedder_loading", model=self._model_name)
        self._model = TextEmbedding(model_name=self._model_name)
        EMBEDDER_BREAKER_STATE.set(0)
        log.info("embedder_loaded", model=self._model_name, dimension=self._dimension)

    async def aclose(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # --- Embedder ----------------------------------------------------------

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def healthy(self) -> bool:
        """False once the breaker opens. Drives `X-Degraded: vector` and the
        degraded-but-200 readiness state."""
        return self._model is not None and self._breaker.current_state != OPEN

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._model is None:
            raise EmbeddingError("embedder not loaded")

        # Fast path: when the breaker is open, fail here rather than paying a thread hop to
        # discover it. This is the latency the breaker exists to save.
        if self._breaker.current_state == OPEN:
            raise EmbeddingError("embedder circuit open")

        loop = asyncio.get_running_loop()

        # The encode runs RAW in the executor — deliberately NOT wrapped in `breaker.call`.
        #
        # Wrapping it there looks natural and is a race. `asyncio.wait_for` cannot cancel a
        # running thread: on timeout it abandons the future, but the thread keeps going and the
        # encode completes a moment later. If the breaker were driven from inside that thread,
        # the abandoned call would report SUCCESS and reset the failure counter that the
        # timeout had just incremented — so a permanently slow embedder would flip between
        # fail=1 and fail=0 forever and the circuit would never open. The degradation still
        # works, silently, at full latency cost, which is the worst of both worlds.
        #
        # So the breaker is driven only from here, on the event loop, by the code that actually
        # knows the outcome. A zombie thread cannot touch it.
        try:
            vectors = await asyncio.wait_for(
                loop.run_in_executor(self._pool, self._encode, texts),
                timeout=self._timeout_s,
            )
        except TimeoutError as exc:
            # A slow embedder IS a failing embedder — ADR-005 lists "slow/down" together.
            self._record_failure()
            raise EmbeddingError(f"embedding timed out after {self._timeout_s}s") from exc
        except Exception as exc:
            self._record_failure()
            raise EmbeddingError(f"embedding failed: {exc}") from exc

        self._record_success()
        return vectors

    # pybreaker exposes no public "increment the counter" / "reset the counter" methods — the
    # only supported way in is to let a call succeed or fail *through* it. So we push a trivial
    # function that does the right thing. The alternative is poking `_state_storage`, which is
    # private and would break on any pybreaker upgrade.

    def _record_failure(self) -> None:
        with contextlib.suppress(_EmbedTimeoutError, pybreaker.CircuitBreakerError):
            self._breaker.call(_raise_timeout)

    def _record_success(self) -> None:
        with contextlib.suppress(pybreaker.CircuitBreakerError):
            self._breaker.call(_noop)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        assert self._model is not None
        # fastembed yields numpy arrays; materialise to plain lists so nothing numpy-shaped
        # leaks across the interface boundary into JSON serialisation.
        return [vec.tolist() for vec in self._model.embed(texts)]


def _raise_timeout() -> None:
    raise _EmbedTimeoutError


def _noop() -> None:
    return None
