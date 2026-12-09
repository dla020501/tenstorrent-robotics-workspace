"""Start/stop this dashboard without tying its lifetime to an interactive shell."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

from .storage import DATA, ROOT, read_json, write_json


def owned_process(pid):
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
        return b"tt_isaac.web:app" in command and b"uvicorn" in command
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["start", "stop", "status"])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    state = read_json(DATA / "service.json", {})
    alive = owned_process(state.get("pid", -1))
    if args.action == "status":
        print(json.dumps({**state, "running": alive}))
        return
    if args.action == "stop":
        if alive:
            os.kill(state["pid"], signal.SIGTERM)
            print(f"Stopped dashboard PID {state['pid']}; device workers remain independently cancellable")
        else:
            print("Dashboard is not running")
        return
    if alive:
        print(f"Already running: http://localhost:{state['port']} (PID {state['pid']})")
        return
    with (DATA / "server.log").open("a") as log:
        child = subprocess.Popen([sys.executable, "-m", "uvicorn", "tt_isaac.web:app",
                                  "--host", args.host, "--port", str(args.port)], cwd=ROOT,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                 start_new_session=True)
    for _ in range(100):
        if child.poll() is not None:
            raise RuntimeError(f"Server exited; see {DATA / 'server.log'}")
        try:
            with urlopen(f"http://127.0.0.1:{args.port}/health", timeout=0.5) as response:
                if json.load(response).get("service") == "tt-isaac":
                    # Confirm this process owns the port, rather than accepting
                    # a health response from another server while bind fails.
                    time.sleep(0.1)
                    if child.poll() is not None:
                        raise RuntimeError("Port is occupied; see server.log")
                    state = {"pid": child.pid, "port": args.port, "host": args.host}
                    write_json(DATA / "service.json", state)
                    print(f"http://localhost:{args.port} (PID {child.pid})")
                    return
        except OSError:
            pass
        time.sleep(0.1)
    child.terminate()
    raise RuntimeError(f"Server did not become ready; see {DATA / 'server.log'}")


if __name__ == "__main__":
    main()
