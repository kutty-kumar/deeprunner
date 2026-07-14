"""Postgres engine + session factory.

`DocumentStore` is deliberately NOT abstracted (LLD §11). Postgres is the system of record
and always will be; an interface here would be ceremony with one implementation and no
second caller to justify it.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from dss.domain.errors import DSSError, StorageError


def create_engine(dsn: str, *, echo: bool = False) -> AsyncEngine:
    return create_async_engine(
        dsn,
        echo=echo,
        pool_size=20,
        max_overflow=10,
        pool_pre_ping=True,  # a recycled-by-the-proxy connection must not surface as a 500
        pool_recycle=1800,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


@asynccontextmanager
async def session_scope(
    factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """Commit on success, roll back on any exception. The document+outbox write depends on this
    being one transaction — that is the whole basis of the outbox pattern.

    Also the one place SQLAlchemy failures become a typed domain error. Without this, Postgres
    being unreachable surfaces as a raw `OperationalError`, which the catch-all handler turns
    into a **500** — telling the caller "we are broken" when the truth is "a dependency is
    down, retry shortly". That distinction is the difference between a client that backs off
    and one that gives up, so it is worth the five lines.
    """
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except DSSError:
            # Already a typed domain error (NotFoundError from a repository, say). It carries
            # its own status; do not bury it under a 503.
            await session.rollback()
            raise
        except (SQLAlchemyError, OSError) as exc:
            # OSError matters as much as SQLAlchemyError here. When the database host is simply
            # *gone* — container stopped, DNS entry withdrawn, network partition — the failure
            # is a socket.gaierror raised while opening the connection, before SQLAlchemy's
            # dialect ever gets a chance to wrap it. Catching only SQLAlchemyError therefore
            # misses the most common real outage and reports it as a 500.
            await session.rollback()
            raise StorageError(f"database unavailable: {type(exc).__name__}") from exc
        except Exception:
            await session.rollback()
            raise
