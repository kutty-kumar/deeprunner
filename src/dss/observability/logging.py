"""structlog wiring.

CLAUDE.md: *every* log line in a request path carries `tenant_id` and `request_id`.
We get that for free via contextvars — the middleware binds them once per request and
every downstream log call inherits them, including logs emitted deep inside adapters.
"""

from __future__ import annotations

import logging
import sys

import structlog
from structlog.contextvars import merge_contextvars
from structlog.types import Processor


def configure_logging(*, level: str = "INFO", json_logs: bool = True) -> None:
    shared: list[Processor] = [
        merge_contextvars,  # <- tenant_id / request_id land here
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    renderer: Processor = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=True)
    )

    structlog.configure(
        processors=[
            *shared,
            # Hand off to the stdlib handler WITHOUT rendering. Rendering here as well as in
            # the ProcessorFormatter below would emit the JSON document twice — once nested
            # as a string inside the `event` field of the other.
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping()[level.upper()]
        ),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # One handler renders everything — our structlog calls and the foreign stdlib loggers
    # (uvicorn, sqlalchemy, opensearch) — so the output is a single uniform JSON stream
    # rather than two interleaved formats.
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.processors.format_exc_info,
                renderer,
            ],
        )
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())

    for noisy in ("uvicorn.access", "opensearch", "elastic_transport", "aiokafka"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)  # type: ignore[no-any-return]
