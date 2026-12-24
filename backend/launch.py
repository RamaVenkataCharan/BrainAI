"""Local Windows-friendly runner for the built-in dashboard."""
import os
import sys
import socket
import threading
import webbrowser
import uvicorn
from startup_check import check

if __name__ == "__main__":
    check()
    if "--check" in sys.argv:
        raise SystemExit(0)
    from main import app
    port = int(os.getenv("EEG_PORT","8000"))
    if "EEG_PORT" not in os.environ:
        # Avoid opening a previous copy of the project when its server is still running.
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1",port))
            except OSError:
                probe.bind(("127.0.0.1",0))
                port = probe.getsockname()[1]
                print(f"Port 8000 is occupied. Opening this copy on port {port}.")
    server = uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=port,log_level="warning"))
    url = f"http://127.0.0.1:{port}/dashboard/"
    print(f"Starting {url}   Press Ctrl+C here to stop.",flush=True)
    def open_when_ready():
        for _ in range(120):
            if server.started:
                webbrowser.open(url)
                return
            if server.should_exit:
                return
            threading.Event().wait(.25)
    if "--no-browser" not in sys.argv:
        threading.Thread(target=open_when_ready,daemon=True).start()
    server.run()
