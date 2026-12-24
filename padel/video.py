"""El vídeo de un partido: un archivo o varios seguidos (la cámara corta la grabación en partes).

Con varios archivos se escribe una lista de ffmpeg (data/<id>/videos.ffconcat) y el partido apunta a
ella: ffmpeg la lee como un único vídeo continuo, así que el análisis, el recorte y la bola trabajan con
un solo eje de tiempo (segundos desde el principio del primer archivo).

Si los vídeos se mueven de sitio (a otro disco, por ejemplo), `find_moved` los busca por nombre y duración
y `relink` apunta el partido a su sitio nuevo.
"""

import json
import os
import subprocess
import time
from functools import lru_cache
from pathlib import Path

PROXY_W = 1280      # ancho de la imagen de análisis; el alto sigue la proporción del vídeo (720 en 16:9, 960 en 4:3)
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".mts", ".m2ts", ".webm"}


def proxy_size(meta: dict) -> tuple[int, int]:
    """(ancho, alto) de la imagen de análisis: en sus píxeles van la calibración, jugadores y bola."""
    if "proxy" in meta:
        return tuple(meta["proxy"])
    return PROXY_W, int(round(PROXY_W * meta["height"] / meta["width"] / 2)) * 2


def proxy_size_of(md) -> tuple[int, int]:
    return proxy_size(json.loads((md / "meta.json").read_text()))


def is_concat(video: str | Path) -> bool:
    return str(video).endswith(".ffconcat")


def input_args(video: str | Path) -> list[str]:
    """Argumentos de entrada de ffmpeg para el vídeo del partido (van justo antes de lo que siga)."""
    if is_concat(video):
        return ["-f", "concat", "-safe", "0", "-i", str(video)]
    return ["-i", str(video)]


@lru_cache(maxsize=256)
def _duration(path: str, mtime_ns: int, size: int) -> float:
    return _probe_one(Path(path))["duration"]


def _durations(video: str | Path) -> tuple[float, ...]:
    out = []
    for p in parts(video):
        st = p.stat()
        out.append(_duration(str(p), st.st_mtime_ns, st.st_size))
    return tuple(out)


def seek_input(video: str | Path, t0: float, dur: float | None = None) -> list[str]:
    """Entrada de ffmpeg empezando en t0 (s desde el principio del partido). Con varios archivos se salta
    directamente al que toca: buscar dentro de la lista obliga a ffmpeg a decodificar todo lo anterior
    (minutos por cada salto en 2.7K). Solo si el tramo cruza de un archivo al siguiente se usa la lista."""
    t0 = max(0.0, t0)
    if is_concat(video):
        start = 0.0
        for p, d in zip(parts(video), _durations(video)):
            if t0 < start + d:
                if dur is None or t0 + dur <= start + d + 0.05:
                    return ["-ss", f"{t0 - start:.3f}", "-i", str(p)]
                break
            start += d
    return ["-ss", f"{t0:.3f}", *input_args(video)]


def _rate(txt: str | None) -> float:
    try:
        num, den = map(float, (txt or "0/0").split("/"))
        return num / den if den else 0.0
    except ValueError:
        return 0.0


def _probe_one(path: Path) -> dict:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True)
    if r.returncode:
        raise ValueError(f"no se puede leer el vídeo {Path(path).name}: {(r.stderr.strip() or 'archivo dañado').splitlines()[-1]}")
    info = json.loads(r.stdout)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"
              and not s.get("disposition", {}).get("attached_pic")), None)
    dur = float(info["format"].get("duration") or (v or {}).get("duration") or 0)
    if v is None or dur <= 0:
        raise ValueError(f"{Path(path).name} no es un vídeo válido")
    w, h = v["width"], v["height"]
    rot = next((d["rotation"] for d in v.get("side_data_list", []) if "rotation" in d), v.get("tags", {}).get("rotate", 0))
    if abs(int(float(rot))) % 180 == 90:      # móvil en vertical: ffmpeg lo endereza al leerlo
        w, h = h, w
    return {"duration": dur, "fps": _rate(v.get("r_frame_rate")) or _rate(v.get("avg_frame_rate")) or 30.0,
            "width": w, "height": h, "codec": v["codec_name"],
            "audio": any(s["codec_type"] == "audio" for s in info["streams"])}


def parts(video: str | Path) -> list[Path]:
    if not is_concat(video):
        return [Path(video)]
    out = []
    for line in Path(video).read_text().splitlines():
        if line.startswith("file "):
            v = line[5:].strip()
            if v.startswith("'") and v.endswith("'"):
                v = v[1:-1]
            out.append(Path(v.replace("'\\''", "'")))
    return out


def there(p: Path) -> bool:
    """¿Está ese archivo? Con el disco a medio desconectar, preguntar ya da error: cuenta como que no."""
    try:
        return p.is_file()
    except OSError:
        return False


def missing(video: str | Path) -> list[Path]:
    """Archivos del partido que ya no están donde estaban (movidos, borrados o disco sin conectar)."""
    try:
        return [p for p in parts(video) if not there(p)]
    except OSError:
        return [Path(video)]


def probe(video: str | Path) -> dict:
    """Metadatos del partido; con varios archivos, la duración es la suma y se guarda dónde empieza cada uno."""
    infos = [_probe_one(p) for p in parts(video)]
    meta = dict(infos[0])
    meta["duration"] = sum(i["duration"] for i in infos)
    meta["audio"] = all(i["audio"] for i in infos)
    if len(infos) > 1:
        t, meta["parts"] = 0.0, []
        for p, i in zip(parts(video), infos):
            if (i["width"], i["height"], i["codec"]) != (meta["width"], meta["height"], meta["codec"]) \
                    or abs(i["fps"] - meta["fps"]) > 0.1:
                raise ValueError(f"{p.name} está grabado con otra calidad que el primero: no se pueden juntar en un partido")
            meta["parts"].append({"file": str(p), "start": round(t, 3), "duration": i["duration"]})
            t += i["duration"]
    meta["proxy"] = list(proxy_size(meta))
    return meta


def write_concat(videos: list[Path], out: Path) -> Path:
    """Lista de ffmpeg con los archivos en orden (rutas absolutas, comillas escapadas)."""
    from padel.config import write_atomic

    lines = ["ffconcat version 1.0"]
    for v in videos:
        lines.append("file '" + str(Path(v).resolve()).replace("'", "'\\''") + "'")
    write_atomic(out, "\n".join(lines) + "\n")
    return out


# ── vídeos que han cambiado de sitio ────────────────────────────────
SKIP_DIRS = {"node_modules", "__pycache__", "site-packages", "$RECYCLE.BIN", "System Volume Information", "snap", "proc", "sys"}


def mounts() -> list[Path]:
    """Discos y pendrives conectados."""
    user = os.environ.get("USER") or Path.home().name
    out = []
    for base in (Path("/run/media") / user, Path("/media") / user, Path("/media"), Path("/mnt")):
        try:
            out += [p for p in sorted(base.iterdir()) if p.is_dir() and os.access(p, os.R_OK) and os.path.ismount(p)]
        except OSError:
            continue
    return list(dict.fromkeys(out))


def find_moved(video: str | Path, meta: dict, folder: Path | None = None, budget_s: float = 15.0) -> dict[str, str | None]:
    """{ruta vieja: ruta nueva | None} de los archivos que faltan, buscados por nombre en `folder` o, si no se
    da, en los discos conectados y la carpeta personal. Se comprueba la duración para no confundirlos."""
    lost = missing(video)
    durs = {p["file"]: p["duration"] for p in meta.get("parts", [])}
    if not durs and meta.get("duration"):
        durs = {str(p): meta["duration"] for p in lost[:1]}
    want: dict[str, list[Path]] = {}
    for p in lost:
        want.setdefault(p.name.lower(), []).append(p)
    found: dict[str, str | None] = {str(p): None for p in lost}
    t_end = time.monotonic() + budget_s
    for root in [Path(folder)] if folder else [*mounts(), Path.home()]:
        depth0 = len(root.parts)
        for cur, dirs, files in os.walk(root, onerror=lambda e: None):
            if time.monotonic() > t_end or all(found.values()):
                return found
            depth = len(Path(cur).parts) - depth0
            dirs[:] = [] if depth >= 6 else sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
            for f in files:
                for old in want.get(f.lower(), []):
                    if found[str(old)]:
                        continue
                    new = Path(cur) / f
                    try:
                        d = durs.get(str(old))
                        if d is None or abs(_probe_one(new)["duration"] - d) < 1.0:
                            found[str(old)] = str(new)
                    except (ValueError, OSError):
                        continue
    return found


def relink(md, moved: dict[str, str | None]) -> None:
    """Apunta el partido a los archivos en su sitio nuevo (los vídeos no se tocan)."""
    from padel.config import write_atomic

    moved = {k: v for k, v in moved.items() if v}
    if not moved:
        return
    m = md.match
    if is_concat(m.video):
        write_concat([Path(moved.get(str(p), str(p))) for p in parts(m.video)], Path(m.video))
    elif m.video in moved:
        m.video = moved[m.video]
        md.save_match(m)
    if (md / "meta.json").exists():
        meta = json.loads((md / "meta.json").read_text())
        for p in meta.get("parts", []):
            p["file"] = moved.get(p["file"], p["file"])
        write_atomic(md / "meta.json", json.dumps(meta, indent=2))
