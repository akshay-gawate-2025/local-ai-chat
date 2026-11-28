"""Summarise Local AI Chat usage and performance from ``events.jsonl``.

Usage:
    python log_report.py                 # last 24 hours, default log folder
    python log_report.py --since 7d      # 30m, 12h, 7d or all
    python log_report.py --dir /path     # a copied or custom log folder
    python log_report.py --json          # machine-readable output
"""

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import platform_support


def parse_since(value: str) -> float:
    """Return the oldest timestamp to include, as seconds since the epoch."""
    if value == "all":
        return 0.0
    match = re.fullmatch(r"(\d+)([mhd])", value)
    if not match:
        raise argparse.ArgumentTypeError("use forms like 30m, 12h, 7d or all")
    seconds = int(match.group(1)) * {"m": 60, "h": 3600, "d": 86400}[match.group(2)]
    return time.time() - seconds


def read_events(directory: Path, oldest: float = 0.0) -> list[dict]:
    events = []
    paths = sorted(directory.glob("events.jsonl*"), reverse=True)
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("ts", 0) >= oldest:
                events.append(event)
    events.sort(key=lambda event: event.get("ts", 0))
    return events


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))
    return round(ordered[index], 2)


def _stats(values):
    values = [value for value in values if isinstance(value, (int, float))]
    if not values:
        return None
    return {
        "n": len(values),
        "p50": _percentile(values, 0.5),
        "p95": _percentile(values, 0.95),
        "max": round(max(values), 2),
    }


def summarise(events: list[dict]) -> dict:
    by_event = defaultdict(list)
    for event in events:
        by_event[event.get("event")].append(event)

    requests = by_event["request_end"]
    per_model = defaultdict(list)
    starts = {event.get("request"): event for event in by_event["request_start"]}
    for event in requests:
        start = starts.get(event.get("request"), {})
        per_model[start.get("model", "?")].append(event)

    summary = {
        "window": {
            "first": events[0]["ts"] if events else None,
            "last": events[-1]["ts"] if events else None,
            "events": len(events),
            "sessions": len({event.get("session") for event in events}),
        },
        "requests": {
            "count": len(requests),
            "outcomes": dict(Counter(event.get("outcome") for event in requests)),
            "errors_by_type": dict(
                Counter(
                    event.get("error_type")
                    for event in requests
                    if event.get("outcome") == "error"
                )
            ),
            "total_s": _stats([event.get("total_s") for event in requests]),
            "ttft_s": _stats([event.get("ttft_s") for event in requests]),
            "variant_create_s": _stats(
                [event.get("variant_create_s") for event in requests]
            ),
            "chars_per_s": _stats([event.get("chars_per_s") for event in requests]),
            "reply_chars": _stats([event.get("reply_chars") for event in requests]),
            "history_chars": _stats(
                [event.get("history_chars") for event in by_event["request_start"]]
            ),
            "by_model": {
                model: {
                    "count": len(items),
                    "total_s": _stats([item.get("total_s") for item in items]),
                    "ttft_s": _stats([item.get("ttft_s") for item in items]),
                }
                for model, items in per_model.items()
            },
        },
        "suspicious_replies": {
            "prompt_leak": sum(1 for event in requests if event.get("prompt_leak")),
            "runaway": sum(1 for event in requests if event.get("runaway")),
            "workspace_is_app_dir": sum(
                1
                for event in by_event["request_start"]
                if event.get("workspace_is_app_dir")
            ),
        },
        "model_loads": {
            "count": len(by_event["model_load"]),
            "failed": sum(1 for e in by_event["model_load"] if not e.get("ok")),
            "duration_s": _stats([e.get("duration_s") for e in by_event["model_load"]]),
        },
        "ollama_calls": _ollama_calls(by_event["ollama_call"]),
        "ui": {
            "stalls": len(by_event["ui_stall"]),
            "worst_stall_s": max(
                (event.get("lag_s", 0) for event in by_event["ui_stall"]), default=0
            ),
        },
        "resources": {
            "peak_rss_mib": max(
                (e.get("rss_mib") or 0 for e in by_event["heartbeat"]), default=None
            ),
            "min_mem_available_gib": min(
                (
                    e["mem_available_gib"]
                    for e in by_event["heartbeat"]
                    if e.get("mem_available_gib") is not None
                ),
                default=None,
            ),
            "ollama_gpu_percent": _stats(
                [
                    model.get("gpu_percent")
                    for event in by_event["ollama_loaded"]
                    for model in event.get("models", [])
                ]
            ),
        },
        "speech": {
            "count": len(by_event["speech_end"]),
            "failed": sum(1 for e in by_event["speech_end"] if not e.get("ok")),
        },
        "usage": dict(
            Counter(
                event.get("action") for event in by_event["ui_action"]
            ).most_common()
        ),
        "crashes": {
            "unhandled_exceptions": len(by_event["unhandled_exception"]),
            "tk_callback_errors": len(by_event["tk_callback_error"]),
        },
    }
    return summary


def _ollama_calls(calls):
    grouped = defaultdict(list)
    for call in calls:
        grouped[f"{call.get('method')} {call.get('endpoint')}"].append(call)
    return {
        key: {
            "count": len(items),
            "failed": sum(1 for item in items if not item.get("ok")),
            "duration_s": _stats([item.get("duration_s") for item in items]),
        }
        for key, items in sorted(grouped.items())
    }


def _fmt(value):
    if isinstance(value, dict) and "p50" in value:
        return f"n={value['n']} p50={value['p50']} p95={value['p95']} max={value['max']}"
    return str(value)


def render(summary: dict) -> str:
    window = summary["window"]
    if not window["events"]:
        return "No events found in this window."
    first = time.strftime("%Y-%m-%d %H:%M", time.localtime(window["first"]))
    last = time.strftime("%Y-%m-%d %H:%M", time.localtime(window["last"]))
    lines = [
        f"Local AI Chat report: {first} to {last}",
        f"{window['events']} events across {window['sessions']} session(s)",
        "",
    ]
    requests = summary["requests"]
    lines += [
        "== Requests ==",
        f"count: {requests['count']}  outcomes: {requests['outcomes']}",
    ]
    if requests["errors_by_type"]:
        lines.append(f"errors by type: {requests['errors_by_type']}")
    for label in ("total_s", "ttft_s", "variant_create_s", "chars_per_s", "reply_chars", "history_chars"):
        if requests[label]:
            lines.append(f"{label}: {_fmt(requests[label])}")
    for model, data in requests["by_model"].items():
        lines.append(
            f"  {model}: {data['count']} request(s), total_s {_fmt(data['total_s'])}, "
            f"ttft_s {_fmt(data['ttft_s'])}"
        )
    suspicious = summary["suspicious_replies"]
    lines += [
        "",
        "== Quality and safety signals ==",
        f"replies that leaked the agent prompt: {suspicious['prompt_leak']}",
        f"runaway or repetitive replies: {suspicious['runaway']}",
        f"requests whose workspace was the app's own folder: {suspicious['workspace_is_app_dir']}",
        "",
        "== Model loads ==",
        f"count: {summary['model_loads']['count']}  failed: {summary['model_loads']['failed']}"
        f"  duration_s: {_fmt(summary['model_loads']['duration_s'])}",
        "",
        "== Ollama calls ==",
    ]
    for key, data in summary["ollama_calls"].items():
        lines.append(
            f"{key}: {data['count']} call(s), {data['failed']} failed, {_fmt(data['duration_s'])}"
        )
    resources = summary["resources"]
    lines += [
        "",
        "== UI and resources ==",
        f"UI stalls (>0.5s): {summary['ui']['stalls']}  worst: {round(summary['ui']['worst_stall_s'], 2)}s",
        f"app peak RSS (MiB): {resources['peak_rss_mib']}  "
        f"lowest free memory (GiB): {resources['min_mem_available_gib']}",
        f"model share on GPU (%): {_fmt(resources['ollama_gpu_percent'])}",
        "",
        "== Usage ==",
        f"speech: {summary['speech']}",
        f"actions: {summary['usage']}",
        f"crashes: {summary['crashes']}",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", type=Path, default=platform_support.log_dir())
    parser.add_argument("--since", type=parse_since, default=parse_since("24h"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.dir.is_dir():
        print(f"Log folder not found: {args.dir}", file=sys.stderr)
        return 1
    summary = summarise(read_events(args.dir, args.since))
    print(json.dumps(summary, indent=2) if args.json else render(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
