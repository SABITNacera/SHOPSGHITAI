"""Tests de la journalisation JSONL asynchrone."""

from __future__ import annotations

import json
import logging
import time

from shopsight.logging_setup import JsonFormatter, configure_logging


def _record(**extra: object) -> logging.LogRecord:
    record = logging.LogRecord(
        name="shopsight", level=logging.INFO, pathname=__file__, lineno=1,
        msg="hello %s", args=("world",), exc_info=None,
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_formatter_emits_one_json_line() -> None:
    payload = json.loads(JsonFormatter().format(_record(event="unit")))
    assert payload["level"] == "INFO"
    assert payload["event"] == "unit"
    assert payload["msg"] == "hello world"
    assert payload["logger"] == "shopsight"
    assert payload["ts"].endswith("Z")


def test_formatter_serializes_exception() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record = logging.LogRecord(
            name="shopsight", level=logging.ERROR, pathname=__file__, lineno=1,
            msg="failure", args=(), exc_info=sys.exc_info(),
        )
    payload = json.loads(JsonFormatter().format(record))
    assert payload["error_type"] == "ValueError"
    assert "boom" in payload["traceback"]


def test_handle_writes_jsonl_file(tmp_path) -> None:
    log_path = tmp_path / "logs" / "run.log"
    with configure_logging(log_path, "INFO", console=False) as handle:
        handle.logger.info("demarrage", extra={"event": "run_start", "run_id": "abc"})
        handle.listener.queue.join()

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "run_start"
    assert payload["msg"] == "demarrage"
    assert payload["run_id"] == "abc"


def test_enqueue_is_cheap(tmp_path) -> None:
    """Le appel Nowait doit rester sous la milliseconde au p95."""
    with configure_logging(tmp_path / "bench.log", "INFO", console=False) as handle:
        timings: list[float] = []
        for index in range(2000):
            start = time.perf_counter_ns()
            handle.logger.info("bench", extra={"event": "bench", "i": index})
            timings.append(time.perf_counter_ns() - start)
        handle.listener.queue.join()

    timings.sort()
    p95 = timings[int(len(timings) * 0.95)] / 1e6
    assert p95 < 1.0
