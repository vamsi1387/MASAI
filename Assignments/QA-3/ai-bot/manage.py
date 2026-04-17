"""
Wrapper script to start, stop, and check the status of the AI ChatBot server.

Usage:
    uv run manage.py start       Start the server (background)
    uv run manage.py stop        Stop the running server
    uv run manage.py status      Check if the server is running
    uv run manage.py restart     Restart the server
"""

import subprocess
import sys
import signal
from pathlib import Path

PID_FILE = Path(__file__).parent / ".server.pid"
HOST = "127.0.0.1"
PORT = 8000


def get_pid():
    """Read the stored server process ID, if it exists."""
    if PID_FILE.exists():
        pid = int(PID_FILE.read_text().strip())
        # Check if the process is actually running
        try:
            # signal 0 doesn't kill — it just checks if the process exists
            import os
            os.kill(pid, 0)
            return pid
        except ProcessLookupError:
            # PID file is stale (process already died)
            PID_FILE.unlink()
            return None
    return None


def start():
    """Start the FastAPI server in the background."""
    pid = get_pid()
    if pid:
        print(f"Server is already running (PID {pid})")
        print(f"  Open http://{HOST}:{PORT}")
        return

    print(f"Starting server on http://{HOST}:{PORT} ...")
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", HOST, "--port", str(PORT), "--reload"],
        stdout=open(".server.log", "w"),
        stderr=subprocess.STDOUT,
    )
    PID_FILE.write_text(str(process.pid))
    print(f"Server started (PID {process.pid})")
    print(f"  Open http://{HOST}:{PORT}")
    print(f"  Logs: tail -f .server.log")


def stop():
    """Stop the running server."""
    pid = get_pid()
    if not pid:
        print("Server is not running.")
        return

    print(f"Stopping server (PID {pid}) ...")
    import os
    try:
        # SIGTERM = graceful shutdown
        os.kill(pid, signal.SIGTERM)
        print("Server stopped.")
    except ProcessLookupError:
        print("Server was already stopped.")
    PID_FILE.unlink(missing_ok=True)


def status():
    """Check if the server is running."""
    pid = get_pid()
    if pid:
        print(f"Server is running (PID {pid})")
        print(f"  URL: http://{HOST}:{PORT}")
    else:
        print("Server is not running.")


def restart():
    """Restart the server."""
    stop()
    start()


COMMANDS = {
    "start": start,
    "stop": stop,
    "status": status,
    "restart": restart,
}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Usage: uv run manage.py <command>")
        print()
        print("Commands:")
        print("  start     Start the server in the background")
        print("  stop      Stop the running server")
        print("  status    Check if the server is running")
        print("  restart   Restart the server")
        sys.exit(1)

    COMMANDS[sys.argv[1]]()
