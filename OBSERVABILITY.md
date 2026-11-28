# Observability

High-level description of how Local AI Chat is monitored and debugged, what was deliberately left out, and where it should go next. Usage details (file locations, `jq` examples, environment variables) are in the [README](README.md#logging-and-monitoring).

## Why

The app used to print to a console that most users never see, and a failure left no trace. Problems such as slow first replies, replies that never finished, or crashes on a background thread could not be investigated after the fact.

## What exists today

| Signal | Where | Purpose |
|---|---|---|
| Application log | `app.log` (rotating, 5 MB x 5) | Normal events, warnings and full tracebacks. Written with the standard `logging` module. |
| Request metrics | `events.jsonl` (rotating) | One JSON `request` event per chat message: model, `num_ctx`, history size, web search on/off, outcome (`ok` / `cancelled` / `error`), time to prepare the model variant, time to first token, total time, reply length. |
| Crash trace | `crash.log` | Python fatal errors (`faulthandler`), e.g. segfaults in native code. |
| Uncaught exceptions | `app.log` | Hooks for the main thread, worker threads and Tk callbacks, so errors in the UI or a background thread are recorded instead of lost. |
| macOS launcher output | `stderr.log` | Console output when the app is started from `Local AI Chat.command`. |

Design points:

- **Standard tooling only.** Python `logging` and JSON Lines; no extra dependencies and no service to run.
- **Local and private.** Nothing leaves the device. Prompts, replies and file contents are not logged; the metrics file holds only counts, lengths, durations and model names.
- **OS and model agnostic.** Log folder comes from `platform_support.log_dir()` (macOS `~/Library/Logs`, Windows `%LOCALAPPDATA%`), and the metrics make no assumption about a model's name or type.
- **Configurable.** `LOCAL_AI_CHAT_LOG_LEVEL` and `LOCAL_AI_CHAT_LOG_DIR`.

Code: `app_logging.py` (setup, exception hooks, `log_event`), plus one `_log_request` call site in `local_chat_app.py` that is written in a `finally` block so every request produces exactly one event.

## What was deliberately left out

An earlier iteration added a heartbeat thread, a UI-freeze watchdog, Ollama polling, per-click UI events, a reply-quality classifier and a report script. These were removed as over-engineered: they cost code and CPU, relied on model-specific heuristics, and the questions they answered are covered by the request event plus the log. Add them back only against a concrete problem.

## Issues this made visible

- A model was selected that was not a chat model, so replies were garbage (a user choice, not an app bug).
- Prior turns were replayed without a limit, so prompts and latency grew with every message; history is now capped per turn and in total.
- The temporary per-request model variant was not unloaded before deletion, leaving models loaded in memory.
- Each first reply in a chat pays a fixed cost for creating that variant (`variant_create_s`, plus the load time inside `ttft_s`).

## Improvement plan

Ordered by value for effort. Each step should be driven by a question the current data cannot answer.

1. **Capture token counts and speed.** Record prompt and completion tokens and tokens per second from Ollama's response metadata. Gives real throughput per model and `num_ctx`.
2. **Reuse the model variant.** Cache one variant per (model, `num_ctx`) instead of creating and deleting it per message. Removes the per-request create cost; use `variant_create_s` and `ttft_s` to confirm the gain.
3. **Classify errors.** Add an `error_type` to failed requests (Ollama unreachable, model missing, timeout, agent error) so failures can be counted by cause.
4. **Add a summary command.** A short script or documented `jq` recipes for p50/p95 latency per model, error rate, and requests per day.
5. **Log schema tests.** Keep a unit test that asserts the `request` event fields, so changes to the schema are intentional. Add a `schema_version` field when the first field changes.
6. **Orphan cleanup on start.** Log (and optionally remove) leftover temporary model variants from a previous crash. Needed until step 2 removes them.
7. **Opt-in resource sampling.** A periodic memory and model-load sample, off by default, for investigating memory pressure on large models.
8. **Privacy controls.** A documented setting to disable the metrics file entirely, and a redaction policy before any debug-level content logging is encouraged.
9. **Optional export.** If remote monitoring is ever needed, emit the same events to OpenTelemetry; the single `log_event` function is the integration point.
10. **Testing on Windows and Intel Macs.** Confirm log paths, rotation and exception hooks on each platform in CI.
