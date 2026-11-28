"""Logging and usage telemetry for Local AI Chat. Everything stays on this device.

Three files are written to the log folder (see ``platform_support.log_dir``):

``app.log``       human-readable log, rotating (5 files x 5 MB)
``events.jsonl``  one JSON object per line for metrics and usage, rotating
``crash.log``     Python fatal-error traces (faulthandler) and stderr when the
                  launcher redirects it

Prompts, replies, file contents and file paths are never written. Events carry
lengths, durations, model names, counts and error types only.

Environment variables:

``LOCAL_AI_CHAT_LOG_LEVEL``    DEBUG, INFO (default), WARNING or ERROR
``LOCAL_AI_CHAT_LOG_CONSOLE``  set to 1 to also print the log to stderr
``LOCAL_AI_CHAT_LOG_DIR``      override the log folder
``LOCAL_AI_CHAT_TELEMETRY``    set to 0 to stop writing ``events.jsonl``
"""

import faulthandler
import json
import logging
import logging.handlers
import os
import platform
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import platform_support

LOGGER_NAME = "localaichat"
SESSION_ID = uuid.uuid4().hex[:8]
MAX_LOG_BYTES = 5 * 1024 * 1024
LOG_BACKUPS = 5
_FORMAT = "%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s"

log = logging.getLogger(LOGGER_NAME)
_events = logging.getLogger(f"{LOGGER_NAME}.events")
_events.propagate = False

_state = {"configured": False, "dir": None, "fault_file": None, "started": time.time()}
_state_lock = threading.Lock()


class _JsonFormatter(logging.Formatter):
    def format(self, record):
        return record.getMessage()


def get_log_dir() -> Path:
    override = os.environ.get("LOCAL_AI_CHAT_LOG_DIR")
    return Path(override) if override else platform_support.log_dir()


def _level_from_env() -> int:
    name = os.environ.get("LOCAL_AI_CHAT_LOG_LEVEL", "INFO").strip().upper()
    return getattr(logging, name, logging.INFO) if name.isalpha() else logging.INFO


def _rotating(path: Path, level: int, formatter: logging.Formatter):
    handler = logging.handlers.RotatingFileHandler(
        path, maxBytes=MAX_LOG_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8"
    )
    handler.setLevel(level)
    handler.setFormatter(formatter)
    return handler


def configure_logging(app_version: str = "") -> Path | None:
    """Install file logging, crash capture and exception hooks. Idempotent.

    Returns the log folder, or ``None`` if the folder cannot be written (the
    app then keeps running with console logging only).
    """
    with _state_lock:
        if _state["configured"]:
            return _state["dir"]
        _state["configured"] = True

    level = _level_from_env()
    root = logging.getLogger()
    # Third-party libraries (including the agent SDK, which logs raw messages
    # containing prompts at DEBUG) stay at INFO or above. Only this app's own
    # logger goes to DEBUG.
    root.setLevel(logging.INFO)
    log.setLevel(level)

    directory = get_log_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        formatter = logging.Formatter(_FORMAT)
        root.addHandler(_rotating(directory / "app.log", logging.DEBUG, formatter))
        if os.environ.get("LOCAL_AI_CHAT_TELEMETRY", "1") != "0":
            events_handler = _rotating(
                directory / "events.jsonl", logging.INFO, _JsonFormatter()
            )
            _events.addHandler(events_handler)
            _events.setLevel(logging.INFO)
        fault_file = open(directory / "crash.log", "a", encoding="utf-8")
        faulthandler.enable(fault_file, all_threads=True)
        _state["fault_file"] = fault_file
        _state["dir"] = directory
    except OSError as error:
        directory = None
        _state["dir"] = None
        sys.stderr.write(f"Local AI Chat: file logging disabled ({error})\n")

    if directory is None or os.environ.get("LOCAL_AI_CHAT_LOG_CONSOLE") == "1":
        console = logging.StreamHandler(sys.stderr)
        console.setLevel(logging.DEBUG)
        console.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(console)

    logging.captureWarnings(True)
    _install_exception_hooks()
    log.info(
        "Logging started: session=%s version=%s dir=%s level=%s",
        SESSION_ID,
        app_version,
        directory,
        logging.getLevelName(level),
    )
    return directory


def _install_exception_hooks():
    previous_excepthook = sys.excepthook

    def excepthook(exc_type, exc, tb):
        if not issubclass(exc_type, KeyboardInterrupt):
            log.critical("Unhandled exception", exc_info=(exc_type, exc, tb))
            log_event("unhandled_exception", error_type=exc_type.__name__, thread="main")
        previous_excepthook(exc_type, exc, tb)

    sys.excepthook = excepthook

    def thread_hook(args):
        if args.exc_type is SystemExit:
            return
        thread_name = args.thread.name if args.thread else "?"
        log.critical(
            "Unhandled exception in thread %s",
            thread_name,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
        log_event(
            "unhandled_exception", error_type=args.exc_type.__name__, thread=thread_name
        )

    threading.excepthook = thread_hook


def log_tk_callback_exception(exc_type, exc, tb):
    """Use as ``root.report_callback_exception`` to record Tk handler errors."""
    log.error("Unhandled exception in a Tk callback", exc_info=(exc_type, exc, tb))
    log_event("tk_callback_error", error_type=exc_type.__name__)


def log_event(event: str, **fields) -> None:
    """Write one structured event. Values must be small and non-sensitive."""
    if not _events.handlers:
        return
    record = {
        "ts": round(time.time(), 3),
        "session": SESSION_ID,
        "event": event,
        **{key: _jsonable(value) for key, value in fields.items()},
    }
    try:
        _events.info(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
    except (TypeError, ValueError):
        log.debug("Could not serialise event %s", event, exc_info=True)


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return round(value, 3) if isinstance(value, float) else value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value][:50]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in list(value.items())[:50]}
    return str(value)


@contextmanager
def timed(event: str, **fields):
    """Log ``event`` with ``duration_s`` and ``ok`` when the block ends."""
    started = time.monotonic()
    outcome = {"ok": True}
    try:
        yield outcome
    except BaseException as error:
        outcome["ok"] = False
        outcome["error_type"] = type(error).__name__
        raise
    finally:
        log_event(
            event,
            duration_s=time.monotonic() - started,
            **fields,
            **outcome,
        )


def system_snapshot() -> dict:
    """Static facts recorded once at start-up to explain later behaviour."""
    memory = platform_support.system_memory_snapshot()
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "mem_total_gib": _gib(memory.get("total")),
        **_tk_versions(),
    }


def _tk_versions() -> dict:
    try:
        import tkinter

        return {"tk": str(tkinter.TkVersion)}
    except Exception:
        return {"tk": None}


def _gib(value):
    return round(value / 1024**3, 2) if value else None


def uptime_s() -> float:
    return time.time() - _state["started"]


def runtime_sample(extra: dict | None = None) -> dict:
    """Process and memory figures for the periodic heartbeat."""
    memory = platform_support.system_memory_snapshot()
    sample = {
        "rss_mib": _mib(platform_support.current_rss_bytes()),
        "threads": threading.active_count(),
        "mem_available_gib": _gib(memory.get("available")),
        "uptime_s": uptime_s(),
    }
    if extra:
        sample.update(extra)
    return sample


def _mib(value):
    return round(value / 1024**2, 1) if value else None


class OutputQuality:
    """Cheap signals for runaway or broken model output, without keeping text.

    Tracks repeated lines and known failure markers while a reply streams.
    Only counts and booleans leave this object.
    """

    PROMPT_LEAK_MARKERS = ("<USER_INFORMATION>", "Conversation ID:")
    MAX_TRACKED_LINES = 5000

    def __init__(self):
        self._partial = ""
        self._seen: dict[int, int] = {}
        self.lines = 0
        self.repeated_lines = 0
        self.prompt_leak = False
        self.chars = 0

    def feed(self, text: str) -> None:
        self.chars += len(text)
        if not self.prompt_leak:
            window = (self._partial[-64:] + text)
            self.prompt_leak = any(marker in window for marker in self.PROMPT_LEAK_MARKERS)
        self._partial += text
        *complete, self._partial = self._partial.split("\n")
        for line in complete:
            line = line.strip()
            if len(line) < 12:
                continue
            self.lines += 1
            key = hash(line)
            count = self._seen.get(key, 0)
            if count:
                self.repeated_lines += 1
            if len(self._seen) < self.MAX_TRACKED_LINES:
                self._seen[key] = count + 1
        if len(self._partial) > 4096:
            self._partial = self._partial[-256:]

    def summary(self) -> dict:
        ratio = self.repeated_lines / self.lines if self.lines else 0.0
        return {
            "lines": self.lines,
            "repeated_line_ratio": round(ratio, 3),
            "prompt_leak": self.prompt_leak,
            "runaway": self.chars > 20000 or (self.lines >= 20 and ratio > 0.5),
        }
