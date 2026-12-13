"""Clips de fotogramas seguidos para etiquetar la bola (y luego entrenar el detector).

Se eligen clips cortos dentro de los puntos detectados, repartidos por todo el partido; la mitad
acaban justo donde termina el punto, que es lo que más interesa (dónde muere la bola). Los
fotogramas se extraen del original (1080p) a JPEG; las etiquetas se guardan en píxeles del proxy
(1280 de ancho; 720 de alto en 16:9, 960 en 4:3), como el resto del proyecto.

data/<id>/ball/clips.json   [{id, t0, n, fps, kind}]
data/<id>/ball/frames/<clip>/<k>.jpg
data/<id>/ball/labels.json  {clip: {k: [x, y] | null}}   (null = la bola no se ve)
"""

import json
import random
import subprocess
from pathlib import Path

from padel.config import MatchDir
from padel.video import seek_input

CLIP_FRAMES = 25


def ball_dir(md: MatchDir) -> Path:
    d = md / "ball"
    d.mkdir(exist_ok=True)
    return d


def make_clips(md: MatchDir, n: int = 60, seed: int = 0) -> list[dict]:
    meta = json.loads((md / "meta.json").read_text())
    fps = meta["fps"]
    pts = json.loads((md / "points.json").read_text())["points"]
    pts = [p for p in pts if p["end"] - p["start"] >= 3.0]
    rnd = random.Random(seed)
    chosen = sorted(rnd.sample(range(len(pts)), min(n, len(pts))))
    dur = CLIP_FRAMES / fps
    out_dir = ball_dir(md)
    clips = []
    for k, i in enumerate(chosen):
        p = pts[i]
        if k % 2 == 0:                       # final del punto
            t0, kind = p["end"] - 0.6 - dur, "final"
        else:                                # en mitad del punto
            t0, kind = rnd.uniform(p["start"] + 0.5, max(p["start"] + 0.6, p["end"] - 1.0 - dur)), "medio"
        cid = f"c{k:03d}"
        fdir = out_dir / "frames" / cid
        fdir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        *seek_input(md.match.video, t0, CLIP_FRAMES / fps), "-frames:v", str(CLIP_FRAMES), "-q:v", "2", "-start_number", "0",
                        str(fdir / "%02d.jpg")], check=True)
        clips.append({"id": cid, "t0": round(t0, 3), "n": CLIP_FRAMES, "fps": fps, "kind": kind,
                      "point_start": p["start"], "near_serves": p["near"]})
    (out_dir / "clips.json").write_text(json.dumps(clips, indent=1))
    return clips


def add_end_clips(md: MatchDir, n: int = 40, seed: int = 1) -> list[dict]:
    """Más clips, sin tocar los ya etiquetados: acaban justo después del último golpe del punto (la bola
    en juego hasta que muere), en puntos que aún no tienen clip."""
    import pandas as pd

    meta = json.loads((md / "meta.json").read_text())
    fps = meta["fps"]
    hits = pd.read_parquet(md / "audio_hits.parquet").t.to_numpy()
    out_dir = ball_dir(md)
    clips = json.loads((out_dir / "clips.json").read_text())
    used = {c["point_start"] for c in clips}
    pts = [p for p in json.loads((md / "points.json").read_text())["points"]
           if p["end"] - p["start"] >= 3.0 and p["start"] not in used]
    rnd = random.Random(seed)
    dur = CLIP_FRAMES / fps
    new = []
    for i in sorted(rnd.sample(range(len(pts)), min(n, len(pts)))):
        p = pts[i]
        h = hits[(hits >= p["start"]) & (hits <= p["end"])]
        if not len(h):
            continue
        t0 = max(p["start"], h[-1] + 0.5 - dur)          # el último golpe y lo que hace la bola después
        cid = f"c{len(clips) + len(new):03d}"
        fdir = out_dir / "frames" / cid
        fdir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        *seek_input(md.match.video, t0, CLIP_FRAMES / fps), "-frames:v", str(CLIP_FRAMES), "-q:v", "2", "-start_number", "0",
                        str(fdir / "%02d.jpg")], check=True)
        new.append({"id": cid, "t0": round(t0, 3), "n": CLIP_FRAMES, "fps": fps, "kind": "final",
                    "point_start": p["start"], "near_serves": p["near"]})
    (out_dir / "clips.json").write_text(json.dumps(clips + new, indent=1))
    return new
