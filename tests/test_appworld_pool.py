"""Exercise the Linux /proc watchdog with disposable, TERM-resistant HTTP workers."""

import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener


def _worker():
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(str(os.getpid()).encode())

    memory = []
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGUSR1, lambda *_: memory.append(bytearray(64 << 20)))
    port = int(sys.argv[sys.argv.index("--port") + 1])
    server = HTTPServer(("127.0.0.1", port), Handler)
    print("worker stdout", flush=True)
    server.serve_forever()


def _exercise_pool(directory):
    root = Path(directory)
    worker = root / "appworld"
    worker.write_text(
        f'#!/bin/bash\nexec "{sys.executable}" "{Path(__file__).resolve()}" "$@"\n'
    )
    worker.chmod(0o755)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    seen = set()

    def replacement():
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            try:
                with opener.open(url, timeout=0.5) as response:
                    pid = int(response.read())
                if pid not in seen:
                    assert pid > 1 and os.getpgid(pid) == proc.pid
                    seen.add(pid)
                    return pid
            except OSError:
                pass
            time.sleep(0.05)
        raise AssertionError("AppWorld did not restart on the original port")

    stdout, stderr = root / "out", root / "err"
    with stdout.open("w") as out, stderr.open("w") as err:
        proc = subprocess.Popen(
            ["bash", "scripts/06a_start_appworld_pool.sh", "1"],
            env=dict(
                os.environ,
                APPWORLD_BIN=str(worker),
                BASE_PORT=str(port),
                CLEANUP_GRACE_SECONDS="1",
                WATCHDOG_INTERVAL="0.1",
                APPWORLD_MAX_RSS_MB="48",
                STARTUP_TIMEOUT="5",
            ),
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 8
            while not stdout.stat().st_size and time.monotonic() < deadline:
                assert proc.poll() is None, stderr.read_text()
                time.sleep(0.05)
            assert stdout.read_text() == f"export APPWORLD_ENV_URLS={url}\n"
            os.kill(replacement(), signal.SIGKILL)
            os.kill(replacement(), signal.SIGUSR1)
            replacement()
            deadline = time.monotonic() + 3
            while (
                " ready at " not in stderr.read_text() and time.monotonic() < deadline
            ):
                time.sleep(0.05)
            proc.terminate()
            assert proc.wait(timeout=4) == 143
            assert all(not Path(f"/proc/{pid}").exists() for pid in seen)
            assert stdout.read_text() == f"export APPWORLD_ENV_URLS={url}\n"
            log = stderr.read_text()
            assert log.count("Respawned") == 2 and " ready at " in log, log
            assert "VmRSS" in log and "survived SIGTERM" in log, log
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=3)


def test_appworld_watchdog_and_bounded_teardown():
    import pytest

    if sys.platform == "linux" and shutil.which("curl"):
        with tempfile.TemporaryDirectory() as directory:
            _exercise_pool(directory)
    elif sys.platform == "win32" and shutil.which("wsl.exe"):
        probe = subprocess.run(
            ["wsl.exe", "-e", "bash", "-c", "command -v python3 && command -v curl"],
            capture_output=True,
            timeout=30,
        )
        if probe.returncode:
            pytest.skip("requires WSL with Python 3 and curl")
        subprocess.run(
            ["wsl.exe", "-e", "python3", "tests/test_appworld_pool.py"],
            timeout=45,
            check=True,
        )
    else:
        pytest.skip("requires Linux /proc, bash, curl and Python 3")


if __name__ == "__main__":
    if "--port" in sys.argv:
        _worker()
    else:
        with tempfile.TemporaryDirectory() as directory:
            _exercise_pool(directory)
