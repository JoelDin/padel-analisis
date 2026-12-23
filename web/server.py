"""Arranque de la aplicación dentro del navegador: sin hilos, sin ffmpeg y sin GPU, pero con las mismas rutas.
Lo ejecuta worker.js; `ROOT` es el prefijo de la web (p. ej. /padel-recortes/app)."""
import os
import sys
import types

os.environ.update(PADEL_WEB="1", PADEL_DATA="/data", PADEL_ROOT=ROOT, HOME="/data")        # noqa: F821
sys.path[:0] = ["/padel", "/extra"]
sys.modules.setdefault("cv2", types.ModuleType("cv2"))     # la visión se queda en el programa del ordenador

import anyio.to_thread


async def _inline(f, *args, **kw):       # en el navegador no hay hilos: se hace ahí mismo
    return f(*args)


anyio.to_thread.run_sync = _inline

from pathlib import Path

from padel.labeling.app import app


def mark_videos(ids):
    """proxy.mp4 vacío = «este partido tiene vídeo» (el de verdad lo sirve el navegador)."""
    ids = set(ids.to_py())
    for d in Path("/data").iterdir():
        if (d / "match.json").exists():
            (d / "proxy.mp4").touch() if d.name in ids else (d / "proxy.mp4").unlink(missing_ok=True)


async def handle(method, path, query, ctype, body):
    from urllib.parse import unquote

    from pyodide.ffi import to_js

    sent = [{"type": "http.request", "body": body.to_bytes() if body is not None else b"", "more_body": False}]
    status, headers, out = 500, {}, []

    async def receive():
        return sent.pop() if sent else {"type": "http.disconnect"}

    async def send(m):
        nonlocal status
        if m["type"] == "http.response.start":
            status = m["status"]
            headers.update({k.decode().lower(): v.decode("latin-1") for k, v in m["headers"]})
        elif m["type"] == "http.response.body":
            out.append(bytes(m.get("body", b"")))
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
             "path": unquote(path), "raw_path": path.encode(), "root_path": "", "query_string": query.encode(),
             "headers": [(b"host", b"localhost"), (b"content-type", ctype.encode())], "client": ("127.0.0.1", 1), "server": ("localhost", 80)}
    try:
        await app(scope, receive, send)
    except Exception as e:                # ya ha respondido con el 500; que la web no se quede colgada
        if not out:
            out.append(f'{{"detail": "{type(e).__name__}"}}'.encode())
    headers.pop("content-length", None)
    return to_js([status, headers, b"".join(out)], dict_converter=__import__("js").Object.fromEntries)


handle
