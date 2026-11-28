"""Logging for Local AI Chat. Everything stays on this device.

Files in the log folder (see ``platform_support.log_dir``):

``app.log``       human-readable log, rotating
``events.jsonl``  one JSON object per line for performance and usage metrics
``crash.log``     Python fatal-error traces (faulthandler)

Prompts, replies and file contents are never logged by the app itself; events
carry only counts, lengths, durations and model names.

Environment variables:

``LOCAL_AI_CHAT_LOG_LEVEL``  DEBUG, INFO (default), WARNING or ERROR. DEBUG also
                             enables debug output from third-party libraries,
                             which can include message text.
``LOCAL_AI_CHAT_LOG_DIR``    write the log files somewhere else
"""

import faulthandler
import json
import logging
import logging.handlers
import os
import sys
import threading
import time
import uuid
from pathlib import Path

import platform_support

SESSION_ID = uuid.uuid4().hex[:8]
MAX_LOG_BYTES = 5 * 1024 * 1024
LOG_BACKUPS = 5

log = logging.getLogger("localaichat")
_events = logging.getLogger("localaichat.events")
_events.propagate = False


def _rotating_handler(path: Path) -> logging.handlers.RotatingFileHandler:
    return logging.handlers.RotatingFileHandler(
        path, maxBytes=MAX_LOG_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8"
    )


def configure_logging(app_version: str = "") -> Path:
    """Start file logging and record uncaught exceptions. Call once at start-up."""
    directory = Path(os.environ.get("LOCAL_AI_CHAT_LOG_DIR") or platform_support.log_dir())
    directory.mkdir(parents=True, exist_ok=True)
    level = os.environ.get("LOCAL_AI_CHAT_LOG_LEVEL", "INFO").upper()

    app_handler = _rotating_handler(directory / "app.log")
    app_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s")
    )
    logging.basicConfig(level=level, handlers=[app_handler])
    logging.captureWarnings(True)

    events_handler = _rotating_handler(directory / "events.jsonl")
    events_handler.setFormatter(logging.Formatter("%(message)s"))
    _events.addHandler(events_handler)
    _events.setLevel(logging.INFO)

    faulthandler.enable(open(directory / "crash.log", "a", encoding="utf-8"))
    sys.excepthook = _log_uncaught
    threading.excepthook = _log_uncaught_in_thread
    log.info("Logging started: session=%s version=%s", SESSION_ID, app_version)
    return directory


def _log_uncaught(exc_type, exc, traceback):
    log.critical("Uncaught exception", exc_info=(exc_type, exc, traceback))


def _log_uncaught_in_thread(args):
    log.critical(
        "Uncaught exception in thread %s",
        args.thread.name if args.thread else "?",
        exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
    )


def log_tk_callback_exception(exc_type, exc, traceback):
    """Use as ``root.report_callback_exception`` to log errors raised in Tk handlers."""
    log.error("Uncaught exception in a Tk callback", exc_info=(exc_type, exc, traceback))


def log_event(event: str, **fields) -> None:
    """Write one structured metrics event. Values must be small JSON types."""
    record = {"ts": round(time.time(), 3), "session": SESSION_ID, "event": event}
    record.update(
        {k: round(v, 3) if isinstance(v, float) else v for k, v in fields.items()}
    )
    _events.info(json.dumps(record, separators=(",", ":")))
