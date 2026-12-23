"""La ventana de escritorio, con un navegador de mentira que se cierra solo."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from padel.desktop import running

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def app(tmp_path, port, seconds):
    b = tmp_path / f"bin{seconds}"
    b.mkdir()
    exe = b / "google-chrome-stable"
    exe.write_text(f"#!/bin/sh\necho \"$@\" >> {tmp_path}/args\nsleep {seconds}\n")
    exe.chmod(0o755)
    env = {**os.environ, "PATH": f"{b}:/usr/bin:/bin", "PADEL_DATA": str(tmp_path / "data"), "XDG_CACHE_HOME": str(tmp_path / "c")}
    return subprocess.Popen([sys.executable, "-m", "padel.cli", "app", "--port", str(port)], env=env, cwd=ROOT)


def test_ventana(tmp_path):
    """Se abre, una segunda ventana usa la misma aplicación, y al cerrar la última se cierra todo."""
    port = free_port()
    a = app(tmp_path, port, 4)
    try:
        t = time.monotonic() + 15
        while not running(port):
            assert time.monotonic() < t and a.poll() is None
            time.sleep(0.1)
        b = app(tmp_path, port, 7)
        time.sleep(5)
        assert running(port) and a.poll() is None        # la primera ventana ya se ha cerrado, pero queda la segunda
        assert b.wait(10) == 0
        assert a.wait(10) == 0
        assert not running(port)
        assert f"--app=http://localhost:{port}/" in (tmp_path / "args").read_text()
    finally:
        for p in (a,):
            if p.poll() is None:
                p.kill()


def test_puerto_ocupado(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        assert app(tmp_path, s.getsockname()[1], 1).wait(20) == 1
