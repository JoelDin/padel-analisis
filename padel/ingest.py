"""Ingesta: metadatos, audio mono a 48 kHz y proxy de 1280 de ancho para análisis (decodifica/codifica en GPU)."""

import json
import shutil
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from padel.config import Match, MatchDir, write_atomic
from padel.video import input_args, missing, probe as probe_video, proxy_size

PROXY_BYTES_S = 1.3e6        # lo que ocupa el vídeo reducido por segundo, por lo alto (medido: 1,08 MB/s a 50 fps)
WAV_BYTES_S = 96_000


def probe(video: Path) -> dict:
    return probe_video(video)


@lru_cache(maxsize=1)
def has_nvenc() -> bool:
    """¿Se puede codificar con la GPU? (se prueba de verdad: que ffmpeg lo liste no significa que funcione)"""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=640x360:d=0.1",
                        "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True)
    return r.returncode == 0


def _ffmpeg(args: list[str], duration: float, progress=None) -> None:
    """ffmpeg con el progreso en `progress("37% …")` y, si falla, su último mensaje en el error."""
    with tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1", "-y", *args],
                                stdout=subprocess.PIPE, stderr=err, text=True)
        last = 0.0
        try:
            for line in proc.stdout:
                k, _, v = line.strip().partition("=")
                if k == "out_time_us" and v.isdigit() and progress and time.monotonic() - last > 1:
                    last = time.monotonic()
                    progress(f"{min(99.0, 100 * int(v) / 1e6 / max(duration, 1)):.1f}%")
        except BaseException:
            proc.kill()
            raise
        if proc.wait():
            err.seek(0)
            msg = [x for x in err.read().strip().splitlines() if x]
            raise RuntimeError("ffmpeg ha fallado: " + (msg[-1] if msg else f"código {proc.returncode}"))


def _check_whole(path: Path, duration: float, video: str) -> None:
    """Si el disco se desconecta a mitad, ffmpeg cree que el vídeo se acaba ahí y termina sin error: que no se dé por
    bueno un partido cortado."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True).stdout.strip()
    got = float(out) if out.replace(".", "", 1).isdigit() else 0.0
    short = duration - got
    if short > max(3.0, duration * 0.01) or (short > 3.0 and missing(video)):
        raise RuntimeError(f"solo se ha podido leer hasta el minuto {got / 60:.0f} de {duration / 60:.0f}: ¿se ha desconectado "
                           "el disco? Vuelve a conectarlo y reinténtalo")


def ingest(md: MatchDir, match: Match, force: bool = False, progress=None) -> None:
    """Audio y vídeo reducido en una sola lectura del original (en un disco externo, leerlo es lo que más tarda).
    Se escriben aparte y se renombran al acabar: si se corta, no queda nada a medias."""
    lost = missing(match.video)
    if lost:
        raise FileNotFoundError("no encuentro " + ", ".join(p.name for p in lost) + ": ¿está conectado el disco?")
    if not (md / "match.json").exists():
        md.save_match(match)
    meta = probe(match.video)
    if not meta["audio"]:
        raise ValueError("el vídeo no tiene sonido, y sin oír los golpes no se pueden encontrar los puntos")
    write_atomic(md / "meta.json", json.dumps(meta, indent=2))
    wav, proxy = md / "audio.wav", md / "proxy.mp4"
    do_wav, do_proxy = force or not wav.exists(), force or not proxy.exists()
    if not do_wav and not do_proxy:
        return
    need = meta["duration"] * (WAV_BYTES_S * do_wav + PROXY_BYTES_S * do_proxy) + 5e8
    free = shutil.disk_usage(md.root).free
    if free < need:
        raise RuntimeError(f"no hay sitio en el disco: hacen falta {need / 1e9:.1f} GB y quedan {free / 1e9:.1f} GB")
    tmp_wav, tmp_proxy = md / "audio.tmp.wav", md / "proxy.tmp.mp4"
    out = []
    if do_wav:
        out += ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", "48000", str(tmp_wav)]
    if do_proxy:
        enc = ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "23"] if has_nvenc() else \
            ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
        out += ["-map", "0:v:0", "-an", "-vf", "scale={}:{}".format(*proxy_size(meta)), *enc,
                "-pix_fmt", "yuv420p", "-g", "30", "-movflags", "+faststart", str(tmp_proxy)]
    try:
        _ffmpeg(["-hwaccel", "cuda" if has_nvenc() else "auto", *input_args(match.video), *out], meta["duration"], progress)
        for done, f in ((do_wav, tmp_wav), (do_proxy, tmp_proxy)):
            if done:
                _check_whole(f, meta["duration"], match.video)
        if do_wav:
            tmp_wav.replace(wav)
        if do_proxy:
            tmp_proxy.replace(proxy)
    finally:
        tmp_wav.unlink(missing_ok=True)
        tmp_proxy.unlink(missing_ok=True)
