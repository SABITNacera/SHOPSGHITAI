"""Journalisation asynchrone (JSONL, rotation quotidienne).

L'appelant ne fait qu'un ``put_nowait`` : le formatage et l'ecriture disque se
font dans un thread dedie, donc l'impact sur la boucle video reste marginal.
"""

from __future__ import annotations

import atexit
import json
import logging
import logging.handlers
import queue
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_RESERVED = {
    "args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName",
    "levelname", "levelno", "lineno", "module", "msecs", "message", "msg", "name",
    "pathname", "process", "processName", "relativeCreated", "stack_info",
    "thread", "threadName", "taskName",
}


class JsonFormatter(logging.Formatter):
    """Formate un enregistrement en une ligne JSON stable."""

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            # ``event`` porte l'evenement structure ; ``msg`` garde le texte lisible.
            "event": getattr(record, "event", message),
            "msg": message,
            "logger": record.name,
        }
        for key, value in record.__dict__.items():
            if key in {"event", "msg"} or key in _RESERVED or key.startswith("_"):
                continue
            payload[key] = value
        if record.exc_info:
            payload["error_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
            payload["traceback"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


@dataclass
class LogHandle:
    """Poignee de journalisation : expose le log et permet l'arret propre."""

    logger: logging.Logger
    listener: logging.handlers.QueueListener
    log_path: Path
    _closed: bool = False

    def close(self) -> None:
        if self._closed:
            return
        self.listener.stop()
        self.logger.handlers.clear()
        self._closed = True

    def __enter__(self) -> LogHandle:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def configure_logging(
    log_path: str | Path | None = None,
    level: str = "INFO",
    console: bool = True,
) -> LogHandle:
    """Installe un logger asynchrone et retourne sa poignee."""
    logger = logging.getLogger("shopsight")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    log_queue: queue.Queue[logging.LogRecord] = queue.Queue()
    logger.addHandler(logging.handlers.QueueHandler(log_queue))

    sinks: list[logging.Handler] = []
    resolved_path = Path(log_path) if log_path is not None else None
    if resolved_path is not None:
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.TimedRotatingFileHandler(
            resolved_path,
            when="midnight",
            backupCount=14,
            encoding="utf-8",
        )
        file_handler.setFormatter(JsonFormatter())
        sinks.append(file_handler)
    if console:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setFormatter(JsonFormatter())
        sinks.append(stream_handler)

    listener = logging.handlers.QueueListener(log_queue, *sinks, respect_handler_level=True)
    listener.start()
    atexit.register(listener.stop)
    return LogHandle(logger=logger, listener=listener, log_path=resolved_path or Path(""))
