"""La aplicación de escritorio: arranca la web local y la abre en una ventana propia, sin terminal ni comandos.

Al cerrar la ventana se cierra también la aplicación, salvo que haya un análisis en marcha: entonces sigue
trabajando por detrás y se cierra sola al acabar (si se vuelve a abrir, la ventana se conecta a la misma).
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from padel.config import DATA_DIR

NAME = "Padel Recortes"
WINDOWS = DATA_DIR / ".ventanas"         # un fichero por ventana abierta, con el pid de quien la vigila
BROWSERS = ["google-chrome-stable", "google-chrome", "chromium", "chromium-browser", "brave-browser", "microsoft-edge-stable"]


def running(port: int) -> bool:
    """¿Ya está la aplicación abierta en este puerto?"""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=2) as r:
            return json.load(r).get("app") == "padel-recortes"
    except (OSError, ValueError):
        return False


def _notify(text: str) -> None:
    if shutil.which("notify-send"):
        subprocess.run(["notify-send", "-a", NAME, NAME, text], capture_output=True)


def _window(url: str) -> bool:
    """Abre la ventana y espera a que se cierre. False si no hay un navegador que sepa hacerlo."""
    exe = next((b for b in map(shutil.which, BROWSERS) if b), None)
    if not exe:
        return False
    profile = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "padel_recortes" / "ventana"
    profile.mkdir(parents=True, exist_ok=True)
    WINDOWS.mkdir(parents=True, exist_ok=True)
    mark = WINDOWS / str(os.getpid())
    mark.touch()
    t0 = time.monotonic()
    try:
        subprocess.run([exe, f"--app={url}", f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
                        "--class=padel-recortes", "--window-size=1440,900", "--autoplay-policy=no-user-gesture-required"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        mark.unlink(missing_ok=True)
    return time.monotonic() - t0 > 3 or _others()       # si se cierra al instante, el navegador no ha arrancado


def _others() -> bool:
    """¿Queda alguna otra ventana abierta?"""
    if not WINDOWS.exists():
        return False
    alive = False
    for f in WINDOWS.iterdir():
        try:
            os.kill(int(f.name), 0)
            cmd = Path(f"/proc/{f.name}/cmdline")        # tras un apagón, ese número puede ser ya de otro programa
            if cmd.exists() and b"padel" not in cmd.read_bytes():
                raise ProcessLookupError
            alive = alive or int(f.name) != os.getpid()
        except (ValueError, ProcessLookupError):
            f.unlink(missing_ok=True)
        except PermissionError:
            pass
    return alive


def launch(port: int = 8765, path: str = "/", window: bool = True) -> int:
    url = f"http://localhost:{port}{path}"
    if running(port):
        if window and not _window(url):
            import webbrowser

            webbrowser.open(url)
        return 0

    import socket

    import uvicorn

    from padel import pipeline
    from padel.labeling.app import app as web

    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            _notify(f"El puerto {port} lo está usando otro programa.")
            print(f"el puerto {port} lo está usando otro programa: prueba con --port", file=sys.stderr)
            return 1
    # las conexiones abiertas (la web pregunta cada poco) no pueden impedir que se cierre
    server = uvicorn.Server(uvicorn.Config(web, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=3))

    def watch():
        while not server.started:
            if server.should_exit:
                return
            time.sleep(0.1)
        if not _window(url):
            import webbrowser

            webbrowser.open(url)          # en una pestaña normal no se sabe cuándo se cierra: está el botón «Cerrar»
            return
        if pipeline.busy_with():
            _notify("El análisis sigue por detrás; te aviso al acabar.")
            while pipeline.busy_with() or _others():
                time.sleep(2)
            _notify("El análisis ha terminado.")
        while _others():
            time.sleep(1)
        server.should_exit = True

    print(f"{NAME}: http://localhost:{port}  (Ctrl+C para cerrar)")
    if window:
        threading.Thread(target=watch, daemon=True).start()
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop_all()
    return 0


def install() -> Path:
    """Acceso en el menú de aplicaciones del usuario."""
    share = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    icon = share / "icons/hicolor/scalable/apps/padel-recortes.svg"
    icon.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).parent / "labeling/static/icon.svg", icon)
    exe = str(Path(sys.executable).with_name("padel")).replace("\\", "\\\\").replace('"', '\\"')
    out = share / "applications/padel-recortes.desktop"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"""[Desktop Entry]
Type=Application
Name={NAME}
Comment=Recorta los puntos, lleva el marcador y saca las estadísticas de tus partidos de pádel
Exec="{exe}" app
Icon={icon}
Terminal=false
Categories=AudioVideo;Video;Sports;
StartupWMClass=padel-recortes
""")
    if shutil.which("update-desktop-database"):
        subprocess.run(["update-desktop-database", str(out.parent)], capture_output=True)
    return out
