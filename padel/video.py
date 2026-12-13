"""El vídeo de un partido: un archivo o varios seguidos (la cámara corta la grabación en partes).

Con varios archivos se escribe una lista de ffmpeg (data/<id>/videos.ffconcat) y el partido apunta a
ella: ffmpeg la lee como un único vídeo continuo, así que el análisis, el recorte y la bola trabajan con
un solo eje de tiempo (segundos desde el principio del primer archivo).
"""

import json
import subprocess
from functools import lru_cache
from pathlib import Path

PROXY_W = 1280      # ancho de la imagen de análisis; el alto sigue la proporción del vídeo (720 en 16:9, 960 en 4:3)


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


@lru_cache(maxsize=None)
def _durations(video: str) -> tuple[float, ...]:
    return tuple(_probe_one(p)["duration"] for p in parts(video))


def seek_input(video: str | Path, t0: float, dur: float | None = None) -> list[str]:
    """Entrada de ffmpeg empezando en t0 (s desde el principio del partido). Con varios archivos se salta
    directamente al que toca: buscar dentro de la lista obliga a ffmpeg a decodificar todo lo anterior
    (minutos por cada salto en 2.7K). Solo si el tramo cruza de un archivo al siguiente se usa la lista."""
    if is_concat(video):
        start = 0.0
        for p, d in zip(parts(video), _durations(str(video))):
            if t0 < start + d:
                if dur is None or t0 + dur <= start + d + 0.05:
                    return ["-ss", f"{t0 - start:.3f}", "-i", str(p)]
                break
            start += d
    return ["-ss", f"{t0:.3f}", *input_args(video)]


def _probe_one(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        check=True, capture_output=True, text=True).stdout
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    num, den = map(int, v["r_frame_rate"].split("/"))
    return {"duration": float(info["format"]["duration"]), "fps": num / den,
            "width": v["width"], "height": v["height"], "codec": v["codec_name"]}


def parts(video: str | Path) -> list[Path]:
    if not is_concat(video):
        return [Path(video)]
    out = []
    for line in Path(video).read_text().splitlines():
        if line.startswith("file "):
            out.append(Path(line[5:].strip().strip("'").replace("'\\''", "'")))
    return out


def probe(video: str | Path) -> dict:
    """Metadatos del partido; con varios archivos, la duración es la suma y se guarda dónde empieza cada uno."""
    infos = [_probe_one(p) for p in parts(video)]
    meta = dict(infos[0])
    meta["duration"] = sum(i["duration"] for i in infos)
    if len(infos) > 1:
        t, meta["parts"] = 0.0, []
        for p, i in zip(parts(video), infos):
            meta["parts"].append({"file": str(p), "start": round(t, 3), "duration": i["duration"]})
            t += i["duration"]
    meta["proxy"] = list(proxy_size(meta))
    return meta


def write_concat(videos: list[Path], out: Path) -> Path:
    """Lista de ffmpeg con los archivos en orden (rutas absolutas, comillas escapadas)."""
    lines = ["ffconcat version 1.0"]
    for v in videos:
        lines.append("file '" + str(v.resolve()).replace("'", "'\\''") + "'")
    out.write_text("\n".join(lines) + "\n")
    return out
