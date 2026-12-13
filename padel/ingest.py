"""Ingesta: metadatos, audio mono a 48 kHz y proxy de 1280 de ancho para análisis (decodifica/codifica en GPU)."""

import json
import subprocess
from pathlib import Path

from padel.config import Match, MatchDir
from padel.video import input_args, probe as probe_video, proxy_size


def probe(video: Path) -> dict:
    return probe_video(video)


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-stats", "-y", *args], check=True)


def ingest(md: MatchDir, match: Match, force: bool = False) -> None:
    video = Path(match.video)
    md.save_match(match)
    meta = probe(video)
    (md / "meta.json").write_text(json.dumps(meta, indent=2))

    if force or not (md / "audio.wav").exists():
        _ffmpeg(*input_args(video), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "48000", str(md / "audio.wav"))

    if force or not (md / "proxy.mp4").exists():
        tmp = md / "proxy.tmp.mp4"
        _ffmpeg("-hwaccel", "cuda", *input_args(video), "-map", "0:v:0", "-an",
                "-vf", "scale={}:{}".format(*proxy_size(meta)), "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "23",
                "-g", "30", "-movflags", "+faststart", str(tmp))
        tmp.rename(md / "proxy.mp4")
