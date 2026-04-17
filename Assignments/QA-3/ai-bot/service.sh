#!/usr/bin/env bash
#
# Wrapper script to start/stop the AI ChatBot service
# Usage:
#   ./service.sh start   — activate venv, install deps, launch uvicorn
#   ./service.sh stop    — stop the running uvicorn process
#   ./service.sh status  — check if the service is running
#   ./service.sh restart — stop then start

set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
PIDFILE="$APP_DIR/.uvicorn.pid"
LOGFILE="$APP_DIR/.uvicorn.log"
HOST="127.0.0.1"
PORT="8000"

# ── Helpers ──────────────────────────────────────────────

ensure_venv() {
    if [ ! -d "$APP_DIR/.venv" ]; then
        echo "Creating virtual environment..."
        cd "$APP_DIR" && uv venv
    fi
}

install_deps() {
    echo "Syncing dependencies..."
    cd "$APP_DIR" && uv sync
}

is_running() {
    [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null
}

# ── Commands ─────────────────────────────────────────────

start_service() {
    if is_running; then
        echo "Service is already running (PID $(cat "$PIDFILE"))"
        echo "  → http://$HOST:$PORT"
        return 0
    fi

    ensure_venv
    install_deps

    echo "Starting AI ChatBot on http://$HOST:$PORT ..."
    cd "$APP_DIR"
    .venv/bin/uvicorn app:app --host "$HOST" --port "$PORT" \
        >> "$LOGFILE" 2>&1 &
    echo $! > "$PIDFILE"
    echo "Started (PID $(cat "$PIDFILE")) — logs at $LOGFILE"
}

stop_service() {
    if ! is_running; then
        echo "Service is not running."
        rm -f "$PIDFILE"
        return 0
    fi

    local pid
    pid=$(cat "$PIDFILE")
    echo "Stopping service (PID $pid)..."
    kill "$pid"
    rm -f "$PIDFILE"
    echo "Stopped."
}

status_service() {
    if is_running; then
        echo "Service is running (PID $(cat "$PIDFILE"))"
        echo "  → http://$HOST:$PORT"
    else
        echo "Service is not running."
        rm -f "$PIDFILE"
    fi
}

# ── Main ─────────────────────────────────────────────────

case "${1:-}" in
    start)   start_service   ;;
    stop)    stop_service    ;;
    restart) stop_service; start_service ;;
    status)  status_service  ;;
    *)
        echo "Usage: $0 {start|stop|restart|status}"
        exit 1
        ;;
esac
