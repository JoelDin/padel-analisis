"""Vídeo resumen: solo los puntos que cuentan, desde el original a 1080p, con el marcador encima.

Durante el punto se ve el marcador de antes; poco después de terminar cambia al nuevo.
Cada clip se codifica en GPU por separado (en paralelo) y luego se concatenan sin recodificar.
"""

import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from padel.config import Match
from padel.render.scoreboard import render
from padel.stats import Point
from padel.video import seek_input

PRE_S = 0.5          # antes del saque
POST_S = 0.5         # después de que muera la bola
SWITCH_S = 0.5       # cuánto tras el fin del punto se actualiza el marcador
MARGIN = (40, 40)    # posición del marcador (px desde arriba a la izquierda, en 1080p)
PARALLEL = 3


@dataclass
class Clip:
    t0: float
    t1: float
    switch: float     # segundo dentro del clip en que se cambia de marcador
    before: Path | None
    after: Path | None


def plan_clips(points: list[Point], workdir: Path, match: Match, duration: float) -> list[Clip]:
    keep = [p for p in points if p.counts]
    clips, cache = [], {}

    def png(score) -> Path:
        key = str(score)
        if key not in cache:
            path = workdir / f"sb_{len(cache):04d}.png"
            render(score, match.teams).save(path)
            cache[key] = path
        return cache[key]

    for i, p in enumerate(keep):
        t0 = max(0.0, p.start - PRE_S)
        t1 = min(duration, p.end + POST_S)
        if i + 1 < len(keep):                        # que no se solape con el saque siguiente
            t1 = min(t1, max(p.end, keep[i + 1].start - PRE_S))
        if clips and t0 < clips[-1].t1:
            t0 = clips[-1].t1
        clips.append(Clip(t0, t1, min(p.end + SWITCH_S, t1) - t0, png(p.before), png(p.after)))
    return clips


def plan_plain(segments: list[tuple[float, float]], duration: float) -> list[Clip]:
    """Clips sin marcador (puntos detectados automáticamente, sin saber aún quién los gana)."""
    clips = []
    for i, (a, b) in enumerate(segments):
        t0, t1 = max(0.0, a - PRE_S), min(duration, b + POST_S)
        if i + 1 < len(segments):
            t1 = min(t1, max(b, segments[i + 1][0] - PRE_S))
        if clips and t0 < clips[-1].t1:
            t0 = clips[-1].t1
        if t1 - t0 < 0.5:
            continue
        clips.append(Clip(t0, t1, 0.0, None, None))
    return clips


def _encode(video: str, clip: Clip, out: Path) -> None:
    dur = clip.t1 - clip.t0
    x, y = MARGIN
    fade = min(0.15, dur / 4)
    audio = f"[0:a]afade=t=in:d={fade:.2f},afade=t=out:st={dur - fade:.3f}:d={fade:.2f}[a]"
    if clip.before is None:
        inputs, graph = [], f"[0:v]format=yuv420p[v];{audio}"
    else:
        inputs = ["-i", str(clip.before), "-i", str(clip.after)]
        graph = (f"[0:v][1:v]overlay={x}:{y}:enable='lt(t,{clip.switch:.3f})'[v1];"
                 f"[v1][2:v]overlay={x}:{y}:enable='gte(t,{clip.switch:.3f})',format=yuv420p[v];{audio}")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-hwaccel", "cuda", "-t", f"{dur:.3f}", *seek_input(video, clip.t0, dur), *inputs,
         "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
         "-c:v", "h264_nvenc", "-preset", "p6", "-cq", "21", "-b:v", "0", "-g", "60",
         "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", str(out)],
        check=True)


def cut(points: list[Point] | None, match: Match, out: Path, duration: float, progress=print,
        segments: list[tuple[float, float]] | None = None) -> list[Clip]:
    """Con `points` (etiquetados, con marcador) o con `segments` (detectados, sin marcador)."""
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        clips = plan_clips(points, tmp, match, duration) if segments is None else plan_plain(segments, duration)
        files = [tmp / f"clip_{i:04d}.mp4" for i in range(len(clips))]
        done = 0
        with ThreadPoolExecutor(PARALLEL) as ex:
            for _ in ex.map(lambda cf: _encode(match.video, *cf), zip(clips, files)):
                done += 1
                if done % 10 == 0 or done == len(clips):
                    progress(f"  {done}/{len(clips)} clips")
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{f.name}'\n" for f in files))
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                        "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    return clips
