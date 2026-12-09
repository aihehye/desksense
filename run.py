"""Launch DeskSense — Acoustic Desk Touchscreen."""

from __future__ import annotations

import threading
import time
import webbrowser

import uvicorn

HOST = "127.0.0.1"
PORT = 8765


def _open_browser_soon() -> None:
    time.sleep(1.1)
    webbrowser.open(f"http://{HOST}:{PORT}")


if __name__ == "__main__":
    print(f"\n  DeskSense starting at http://{HOST}:{PORT}")
    print("  Press Ctrl+C to stop.\n")
    threading.Thread(target=_open_browser_soon, daemon=True).start()
    uvicorn.run("desksense.server:app", host=HOST, port=PORT, log_level="warning")
