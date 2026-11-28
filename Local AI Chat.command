#!/usr/bin/env bash
# Double-click launcher for macOS (the counterpart of "Local AI Chat.bat").
cd "$(dirname "$0")" || exit 1

if [ ! -x .venv/bin/python ]; then
    echo "Project Python was not found: $(pwd)/.venv/bin/python"
    echo "Run ./setup_mac.sh first."
    read -r -p "Press Return to close."
    exit 1
fi

LOG_DIR="$HOME/Library/Logs/LocalAIChat"
mkdir -p "$LOG_DIR"
nohup .venv/bin/python local_chat_app.py >>"$LOG_DIR/stderr.log" 2>&1 &
disown
