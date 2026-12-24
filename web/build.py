"""Construye la versión web en una carpeta lista para GitHub Pages (o cualquier servidor de ficheros).

    python web/build.py [_site] [--mismo-ejemplo]        (sin volver a generar el partido de ejemplo)

Solo lleva los módulos de Python que usa la web (marcador, estadísticas, biblioteca), no los de análisis de vídeo.
"""
import hashlib
import io
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PYODIDE = "314.0.8"
WEB, ROOT = Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent
MODULES = ["__init__.py", "config.py", "video.py", "library.py", "pipeline.py", "review.py", "share.py", "stats.py", "report_pdf.py", "court.py",
           "scoring/__init__.py", "scoring/auto.py", "scoring/engine.py", "labeling/app.py",
           "perception/__init__.py", "perception/identity.py", "perception/tables.py",
           "events/__init__.py", "events/serve.py", "events/features.py", "events/winner.py"]


def _zip(files: dict[str, bytes]) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for n in sorted(files):
            z.writestr(zipfile.ZipInfo(n), files[n], zipfile.ZIP_DEFLATED)
    return b.getvalue()


def main(out: Path, keep_demo: bool = False) -> None:
    demo = (out / "ejemplo.padel").read_bytes() if keep_demo and (out / "ejemplo.padel").exists() else None
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    static = ROOT / "padel/labeling/static"
    shutil.copytree(static, out / "app/static")
    code = {f"padel/{m}": (ROOT / "padel" / m).read_bytes() for m in MODULES if (ROOT / "padel" / m).exists()}
    code |= {f"padel/labeling/static/{p.name}": p.read_bytes() for p in static.glob("*.html")}
    (out / "padel.zip").write_bytes(_zip(code))
    build = hashlib.sha1((out / "padel.zip").read_bytes() + (WEB / "server.py").read_bytes()).hexdigest()[:10]
    for f in ("index.html", "shell.js", "worker.js", "server.py"):
        (out / f).write_text((WEB / f).read_text().replace("@PYODIDE@", PYODIDE).replace("@BUILD@", build))
    # lo que se guarda para abrirla sin conexión; con cualquier cambio cambia `web`, y el navegador lo renueva entero
    files = ["shell.js", "worker.js", *sorted(str(p.relative_to(out)) for p in (out / "app/static").rglob("*") if p.is_file())]
    web = hashlib.sha1(b"".join((out / f).read_bytes() for f in ["index.html", *files]) + build.encode()).hexdigest()[:10]
    names = ", ".join(f"'{f}'" for f in ["./", *files, f"server.py?v={build}", f"padel.zip?v={build}"])
    (out / "sw.js").write_text((WEB / "sw.js").read_text().replace("@WEB@", web).replace("/*@FILES@*/", names))
    # reportlab (Python puro) para el informe en PDF
    tmp = out / ".pip"
    pip = [sys.executable, "-m", "pip"] if _pip() else ["uv", "pip"]
    subprocess.run([*pip, "install", "-q", "--target", str(tmp), "--no-deps", "reportlab>=4", "charset-normalizer"], check=True)
    extra = {str(p.relative_to(tmp)): p.read_bytes() for d in ("reportlab", "charset_normalizer") for p in (tmp / d).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".so"}
    (out / "extra.zip").write_bytes(_zip(extra))
    shutil.rmtree(tmp)
    (out / ".nojekyll").touch()
    # el partido de ejemplo (inventado)
    if demo:
        (out / "ejemplo.padel").write_bytes(demo)
    else:
        subprocess.run([sys.executable, str(WEB / "ejemplo.py"), str(out / "ejemplo.padel")], check=True, cwd=ROOT)
    leaks = [str(p) for p in out.rglob("*") if p.is_file() and re.search(rb"/home/\w+|/run/media/\w+", p.read_bytes())]
    if leaks:
        raise SystemExit(f"hay rutas de este ordenador en: {leaks}")
    print(f"{out}: {sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) / 1e6:.1f} MB")


def _pip() -> bool:
    return subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True).returncode == 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(Path(args[0] if args else "_site").resolve(), "--mismo-ejemplo" in sys.argv)
