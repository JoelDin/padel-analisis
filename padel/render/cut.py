"""Vídeo resumen: solo los puntos que cuentan, desde el original y con su misma resolución, con el marcador encima.

Durante el punto se ve el marcador de antes; al terminar cambia al nuevo.
Cada clip se codifica por separado (en paralelo; en GPU si se puede) y luego se concatenan sin recodificar la
imagen. El sonido va sin comprimir en los clips y se comprime una sola vez al unirlos: así no se acumulan los
silencios que el AAC mete en cada archivo y no se desfasa. Al unirlos se va borrando cada clip ya copiado, para no
necesitar el doble de sitio. El vídeo solo aparece en su carpeta cuando está entero.
"""

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from padel.config import Match
from padel.render.scoreboard import render
from padel.stats import Point
from padel.video import missing, parts, probe, seek_input

PRE_S = 0.5          # antes del saque
POST_S = 0.5         # después de que muera la bola
LAST_S = 2.5         # …y en el último, para que dé tiempo a ver el resultado
SWITCH_S = 0.5       # cuánto tras el fin del punto se actualiza el marcador
SHOW_S = 0.3         # lo mínimo que se ve el marcador nuevo antes de cortar
MIN_CLIP_S = 0.5     # menos que esto no es un clip
MARGIN = (40, 40)    # posición del marcador (px desde arriba a la izquierda, en 1080p)
PARALLEL = 3
MAX_SIDE = 4096      # lo más grande que codifica h264_nvenc (y que reproduce casi todo)
QUALITIES = (21, 26)      # calidad normal y la de cuando no cabe (más número, menos calidad y menos tamaño)
BPP = {21: 0.35, 26: 0.2}       # bits por píxel que salen, como mucho, con cada una…
OF_SOURCE = {21: 0.95, 26: 0.55}      # …y parte de lo que ocupa el original
SPARE = 300e6        # bytes que se dejan siempre libres
WORK = ".clips_"     # carpeta de los clips temporales: .clips_<pid>_…


GONE = "solo se ha podido leer una parte del vídeo original: ¿se ha desconectado el disco? Vuelve a conectarlo y reinténtalo"


class CutError(RuntimeError):
    """No se ha podido montar el vídeo; el mensaje es para el usuario."""


@dataclass
class Clip:
    t0: float
    t1: float
    switch: float     # segundo dentro del clip en que se cambia de marcador
    before: Path | None
    after: Path | None


def scoreboard_scale(width: int, height: int) -> float:
    """El marcador está pensado para 1080p: en otros tamaños tiene que ocupar lo mismo."""
    return min(width / 1920, height / 1080) if width >= height else width / 1080 * 0.75


def plan_clips(points: list[Point], workdir: Path, match: Match, duration: float, scale: float = 1.0) -> list[Clip]:
    keep = [p for p in points if p.counts]
    clips, cache = [], {}

    def png(score) -> Path:
        key = (str(score), score.server_team)
        if key not in cache:
            path = workdir / f"sb_{len(cache):04d}.png"
            render(score, match.teams, scale).save(path)
            cache[key] = path
        return cache[key]

    for p, (t0, t1) in zip(keep, _spans([(p.start, p.end) for p in keep], duration)):
        if t1 - t0 >= MIN_CLIP_S:
            switch = min(p.end + SWITCH_S, max(p.end, t1 - SHOW_S)) - t0
            clips.append(Clip(t0, t1, min(max(switch, 0.0), t1 - t0), png(p.before), png(p.after)))
    if clips and match.teams:
        last = clips[-1]
        last.t1 = max(last.t1, min(duration, last.t1 - POST_S + LAST_S))
    return clips


def plan_plain(segments: list[tuple[float, float]], duration: float) -> list[Clip]:
    """Clips sin marcador (puntos detectados automáticamente, sin saber aún quién los gana)."""
    return [Clip(t0, t1, 0.0, None, None) for t0, t1 in _spans(segments, duration) if t1 - t0 >= MIN_CLIP_S]


def _spans(segments: list[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    """Trozos de vídeo de cada punto, con su margen, sin repetir nada (los que se quedan en nada, vacíos)."""
    out, prev = [], 0.0
    for i, (a, b) in enumerate(segments):
        b = max(a, b)
        t0, t1 = max(prev, a - PRE_S), min(duration, b + POST_S)
        if i + 1 < len(segments):                    # que no se solape con el saque siguiente
            t1 = min(t1, max(b, segments[i + 1][0] - PRE_S))
        out.append((t0, max(t0, t1)))
        prev = max(prev, t1)
    return out


# ── codificación ────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def has_nvenc() -> bool:
    """¿Se puede codificar con la tarjeta gráfica? (que ffmpeg lo traiga no quiere decir que funcione)"""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                        "color=size=640x360:rate=30:duration=0.2", "-c:v", "h264_nvenc", "-f", "null", "-"],
                       capture_output=True)
    return r.returncode == 0


@dataclass
class Format:
    """Cómo salen todos los clips (tienen que ser iguales para poder unirlos sin recodificar)."""
    width: int
    height: int
    resize: bool
    fps: Fraction
    gpu: bool
    quality: int
    sound: list[bool]            # si cada archivo del partido tiene sonido
    starts: list[float]          # y dónde empieza cada uno
    source_bps: float            # bits por segundo del original
    duration: float              # lo que dura el original

    def video_args(self) -> list[str]:
        if self.gpu:
            return ["-c:v", "h264_nvenc", "-preset", "p6", "-cq", str(self.quality), "-b:v", "0", "-g", "60"]
        return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(self.quality), "-g", "60"]

    def has_sound(self, t0: float, t1: float) -> bool:
        ends = [*self.starts[1:], float("inf")]
        return all(s for s, a, b in zip(self.sound, self.starts, ends) if a < t1 and b > t0)


def output_format(video: str, gpu: bool, quality: int = QUALITIES[0]) -> Format:
    meta = probe(video)
    k = min(1.0, MAX_SIDE / max(meta["width"], meta["height"]))
    w, h = (int(meta[x] * k / 2) * 2 for x in ("width", "height"))
    files = parts(video)
    sound = [probe(p).get("audio", True) for p in files]
    return Format(w, h, (w, h) != (meta["width"], meta["height"]), Fraction(meta["fps"]).limit_denominator(1001),
                  gpu, quality, sound, [p["start"] for p in meta.get("parts", [])] or [0.0],
                  8 * sum(p.stat().st_size for p in files) / meta["duration"], meta["duration"])


def _run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    if r.returncode:
        lines = [x for x in r.stderr.strip().splitlines() if x.strip()]
        raise CutError(lines[-1] if lines else f"ffmpeg ha fallado (código {r.returncode})")
    return r.stdout


def _encode(video: str, clip: Clip, out: Path, fmt: Format) -> None:
    n = max(1, round((clip.t1 - clip.t0) * fmt.fps))
    dur = float(n / fmt.fps)
    x, y = (round(m * scoreboard_scale(fmt.width, fmt.height)) for m in MARGIN)
    fade = min(0.15, dur / 4)
    src = seek_input(video, clip.t0, dur)
    pics = [] if clip.before is None else ["-i", str(clip.before), "-i", str(clip.after)]
    graph = f"[0:v]fps={fmt.fps}:start_time=0" + (f",scale={fmt.width}:{fmt.height}" if fmt.resize else "")
    if clip.before is None:
        graph += ",format=yuv420p[v]"
    else:
        graph += (f"[v0];[v0][1:v]overlay={x}:{y}:enable='lt(t,{clip.switch:.3f})'[v1];"
                  f"[v1][2:v]overlay={x}:{y}:enable='gte(t,{clip.switch:.3f})',format=yuv420p[v]")
    audio = []
    if any(fmt.sound):
        if fmt.has_sound(clip.t0, clip.t1):
            graph += (f";[0:a]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,apad,atrim=duration={dur:.6f},"
                      f"afade=t=in:d={fade:.2f},afade=t=out:st={dur - fade:.3f}:d={fade:.2f}[a]")
        else:                                            # un archivo mudo entre otros con sonido
            graph += f";anullsrc=r=48000:cl=stereo,atrim=duration={dur:.6f}[a]"
        audio = ["-map", "[a]", "-c:a", "pcm_s16le"]
    log = _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-progress", "pipe:1", "-y", *(["-hwaccel", "cuda"] if fmt.gpu else []),
          "-t", f"{dur + 0.5:.3f}", *src, *pics, "-filter_complex", graph, "-map", "[v]", "-frames:v", str(n),
          *fmt.video_args(), "-video_track_timescale", "90000", *audio, str(out)])
    if not out.exists() or out.stat().st_size < 1000:
        raise CutError("no hay imagen en ese momento del vídeo")
    # si el disco desaparece a mitad, ffmpeg cree que el vídeo se acaba ahí y no da error (al final del todo sí puede
    # faltar un poco: la imagen y el sonido no siempre duran lo mismo)
    got = [int(x[6:]) for x in log.splitlines() if x.startswith("frame=") and x[6:].strip().isdigit()]
    if n - (got[-1] if got else 0) > fmt.fps and (clip.t1 < fmt.duration - max(3.0, 0.01 * fmt.duration) or missing(video)):
        raise CutError(GONE)


def _clock(t: float) -> str:
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}" if t >= 3600 else f"{int(t // 60)}:{int(t % 60):02d}"


# ── espacio en disco ────────────────────────────────────────────────
def _size(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{max(1, round(n / 1e6))} MB"


def expected_size(clips: list[Clip], fmt: Format) -> float:
    """Lo que ocupará el vídeo, más bien por lo alto."""
    secs = sum(c.t1 - c.t0 for c in clips)
    pixels = fmt.width * fmt.height * float(fmt.fps) * BPP[fmt.quality]
    return secs * (min(pixels, max(fmt.source_bps * OF_SOURCE[fmt.quality], pixels / 5)) / 8 + 200e3)


def _fits(dest: Path, need: float) -> bool:
    return shutil.disk_usage(dest).free - SPARE >= need


def _clean_stale(folder: Path) -> None:
    """Clips de un montaje que se cortó a mitad (el proceso ya no existe): solo ocupan sitio."""
    dead = lambda pid: pid.isdigit() and int(pid) != os.getpid() and not Path(f"/proc/{pid}").exists()
    for d in folder.glob(f"{WORK}*"):
        if dead(d.name.removeprefix(WORK).split("_")[0]):
            shutil.rmtree(d, ignore_errors=True)
    for f in folder.glob(".*.tmp.mp4"):                 # el vídeo a medio unir
        if dead(f.name.removesuffix(".tmp.mp4").rpartition(".")[2]):
            f.unlink(missing_ok=True)


def _too_big(dest: Path, need: float) -> CutError:
    return CutError(f"no hay sitio para el vídeo: ocupará unos {_size(need)} y en el disco "
                    f"de «{dest}» quedan {_size(shutil.disk_usage(dest).free)}. Libera espacio o guárdalo en otra carpeta")


# ── montaje ─────────────────────────────────────────────────────────
def cut(points: list[Point] | None, match: Match, out: Path, duration: float, progress=print,
        segments: list[tuple[float, float]] | None = None) -> list[Clip]:
    """Con `points` (etiquetados, con marcador) o con `segments` (detectados, sin marcador)."""
    lost = missing(match.video)
    if lost:
        raise CutError(f"no se encuentra el vídeo original: {lost[0]}. ¿Está conectado el disco?")
    out = Path(out).absolute()
    if out.resolve() in {p.resolve() for p in parts(match.video)}:
        raise CutError("el vídeo de salida no puede ser el mismo archivo que el original")
    out.parent.mkdir(parents=True, exist_ok=True)
    _clean_stale(out.parent)
    fmt = output_format(match.video, has_nvenc())
    if segments is None:
        plan = lambda tmp: plan_clips(points, tmp, match, duration, scoreboard_scale(fmt.width, fmt.height))
        rough = plan_plain([(p.start, p.end) for p in points if p.counts], duration)
    else:
        plan = lambda tmp: plan_plain(segments, duration)
        rough = plan(None)
    if not rough:
        raise CutError("no hay ningún punto que poner en el vídeo")
    for fmt.quality in QUALITIES:                       # si no cabe con la calidad de siempre, un poco menos
        need = expected_size(rough, fmt)
        if _fits(out.parent, need):
            break
    else:
        raise _too_big(out.parent, need)
    if fmt.quality != QUALITIES[0]:
        progress("queda poco sitio en el disco: se baja un poco la calidad para que quepa")
    part = out.with_name(f".{out.stem}.{os.getpid()}.tmp.mp4")
    try:
        with TemporaryDirectory(dir=out.parent, prefix=f"{WORK}{os.getpid()}_") as tmp:
            tmp = Path(tmp)
            clips = plan(tmp)
            for c in clips:                             # un número entero de fotogramas: imagen y sonido duran igual
                c.t1 = c.t0 + float(max(1, round((c.t1 - c.t0) * fmt.fps)) / fmt.fps)
            files = [tmp / f"clip_{i:04d}.mov" for i in range(len(clips))]
            try:
                _encode_all(match.video, clips, files, fmt, progress)
            except _GpuFailed as e:                     # ocupada, sin memoria…: todos de nuevo, que no se pueden mezclar
                progress(f"la tarjeta gráfica ha fallado ({e}): se monta con el procesador, que tarda más")
                fmt.gpu = False
                _encode_all(match.video, clips, files, fmt, progress)
            progress("uniendo los clips")
            _join(files, [c.t1 - c.t0 for c in clips], part)
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)
    return clips


class _GpuFailed(Exception):
    pass


def _join(files: list[Path], durs: list[float], out: Path) -> None:
    """Une los clips. Cada uno se borra cuando ya se ha copiado, así que hace falta poco más que lo que ocupa el vídeo."""
    lst = files[0].with_name("list.txt")
    lst.write_text("".join(f"file '{f.name}'\n" for f in files))
    ends = [sum(durs[:i + 1]) for i in range(len(durs))]
    with open(files[0].with_name("error.txt"), "w+") as err:
        proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-progress", "pipe:1",
                                 "-stats_period", "0.2", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "copy",
                                 "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)],
                                stdout=subprocess.PIPE, stderr=err, text=True)
        try:
            gone = 0
            for line in proc.stdout:
                key, _, v = line.strip().partition("=")
                while key == "out_time_us" and v.isdigit() and gone < len(files) - 1 and int(v) / 1e6 > ends[gone] + 5:
                    files[gone].unlink(missing_ok=True)
                    gone += 1
            code = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        err.seek(0)
        lines = err.read().strip().splitlines()
    if code:
        full = shutil.disk_usage(out.parent).free < 50e6
        raise CutError(f"se ha llenado el disco de «{out.parent}» al unir los clips" if full else
                       f"no se han podido unir los clips: {lines[-1] if lines else f'código {code}'}")
    if sum(durs) - probe(out)["duration"] > 1.0:         # un clip que no se puede leer corta el vídeo ahí sin dar error
        raise CutError("no se han podido unir todos los clips: reinténtalo")


def _encode_all(video: str, clips: list[Clip], files: list[Path], fmt: Format, progress) -> None:
    dest = files[0].parent.parent
    # en 2.7K o más cada clip ocupa casi 1 GB de memoria: de dos en dos
    ex = ThreadPoolExecutor(PARALLEL if fmt.gpu and fmt.width * fmt.height <= 3e6 else 2)

    def one(i: int) -> None:
        for attempt in (1, 2):                      # la GPU a veces falla una vez (otro programa la llena un momento)
            try:
                return _encode(video, clips[i], files[i], fmt)
            except (CutError, OSError) as e:
                if missing(video):                      # no es culpa de la tarjeta gráfica: no sirve de nada repetirlo
                    raise CutError(GONE) from None
                if shutil.disk_usage(files[i].parent).free < 50e6:
                    raise CutError(f"se ha llenado el disco de «{dest}» mientras se montaba el vídeo") from None
                if attempt == 2:
                    if fmt.gpu:
                        raise _GpuFailed(str(e)) from None
                    raise CutError(f"no se ha podido cortar el punto {i + 1} (minuto {_clock(clips[i].t0)}): {e}") from None

    try:
        size = secs = 0.0
        total = sum(c.t1 - c.t0 for c in clips)
        for i, _ in enumerate(ex.map(one, range(len(clips)))):
            size, secs = size + files[i].stat().st_size, secs + clips[i].t1 - clips[i].t0
            # con unos cuantos hechos ya se sabe de verdad lo que ocupará: si no cabe, mejor saberlo ya
            if i + 1 == min(8, len(clips)):
                if shutil.disk_usage(dest).free < size / secs * (total - secs) + 50e6:
                    raise _too_big(dest, size / secs * total)
            progress(f"  {i + 1}/{len(clips)} clips")
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
