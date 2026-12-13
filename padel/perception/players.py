"""Detección de personas con pose (YOLO11-pose) y su posición en la pista en metros.

Tres pasadas por frame, leyendo el ORIGINAL (1080p, decodificado en GPU):
- imagen completa reducida a 720p (modelo m): jugadores del lado cercano;
- mitad lejana recortada y ampliada x2 (modelo x): los del fondo que están en la red;
- franja del fondo lejano ampliada x3 (modelo x): el sacador y los que restan al fondo, que miden
  ~40 px, están detrás de la red y la malla y a menudo van de oscuro contra la pared oscura.
Se guarda todo (también la gente de fuera de la pista); el filtrado y la identidad van después.
Coordenadas de imagen en píxeles del proxy (1280 de ancho, el alto según la proporción), igual que la calibración.
"""

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from padel.video import input_args

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
NEAR_MODEL, FAR_MODEL = "yolo11m-pose.pt", "yolo11x-pose.pt"
ANALYSIS_FPS = 7.5
BATCH = 16
# recortes de la mitad lejana: (rango de y en metros, ampliación, lote)
FAR_CROPS = [((9.5, 21.5), 2.0, 16), ((15.5, 21.5), 3.0, 8)]
PROXY_W = 1280
L_ANKLE, R_ANKLE = 15, 16
STALE_PX = 40          # si la calibración mueve los recortes del fondo más que esto, hay que volver a detectar


def foot_points(boxes: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Punto de apoyo: media de los tobillos si se ven, si no el centro del borde inferior de la caja."""
    feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)
    ank = kps[:, [L_ANKLE, R_ANKLE]]
    ok = (ank[:, :, 2] > 0.5).all(axis=1)
    feet[ok] = ank[ok, :, :2].mean(axis=1)
    return feet


def to_court(pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 2), np.float32)
    return cv2.perspectiveTransform(pts[None].astype(np.float32), H)[0]


def crop_box(H: np.ndarray, src_w: int, src_h: int, y_range: tuple[float, float]) -> tuple[int, int, int, int]:
    """Caja (en píxeles del original) que cubre la franja de pista y_range (metros) más margen para las cabezas."""
    Hinv = np.linalg.inv(H)
    corners = np.float32([[-1.5, y_range[0]], [11.5, y_range[0]], [-1.5, y_range[1]], [11.5, y_range[1]]])
    img = cv2.perspectiveTransform(corners[None], Hinv)[0] * (src_w / PROXY_W)
    x0, x1 = img[:, 0].min(), img[:, 0].max()
    y0, y1 = img[:, 1].min(), img[:, 1].max()
    head = 65 * src_h / 1080 * 1.4                 # una persona al fondo mide ~65 px en 1080p, más margen
    x0, x1 = max(0, x0 - 20), min(src_w, x1 + 20)
    y0, y1 = max(0, y0 - head), min(src_h, y1 + 10)
    return int(x0), int(y0), int(x1), int(y1)


def _frames(video: str, w: int, h: int, fps: float, until: float | None = None):
    """Frames BGR del original a `fps`, decodificados con NVDEC vía ffmpeg."""
    lim = ["-t", f"{until:.2f}"] if until else []
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda", *lim, *input_args(video), "-map", "0:v:0",
           "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 4)
    size = w * h * 3
    i = 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        proc.kill()


def _dets(result, scale: float, offset: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cajas, confianzas y keypoints en píxeles del proxy."""
    if result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 17, 3))
    b = result.boxes.xyxy.cpu().numpy() * scale
    b[:, [0, 2]] += offset[0]
    b[:, [1, 3]] += offset[1]
    k = result.keypoints.data.cpu().numpy().copy()
    k[:, :, :2] = k[:, :, :2] * scale + np.array(offset)
    return b, result.boxes.conf.cpu().numpy(), k


def detect_players(video: str, meta: dict, court_json: Path, out: Path, progress=print,
                   until: float | None = None) -> pd.DataFrame:
    from ultralytics import YOLO

    near, far = YOLO(MODEL_DIR / NEAR_MODEL), YOLO(MODEL_DIR / FAR_MODEL)
    H = np.array(json.loads(court_json.read_text())["H_img_to_court"])
    W, Hh = meta["width"], meta["height"]
    to_proxy = PROXY_W / W
    proxy = (PROXY_W, int(round(Hh * to_proxy)))
    crops = [(crop_box(H, W, Hh, yr), sc, bs, yr[0]) for yr, sc, bs in FAR_CROPS]
    total = int((until or meta["duration"]) * ANALYSIS_FPS)
    rows, batch = [], []

    def predict(model, imgs, bs, **kw):
        out = []
        for k in range(0, len(imgs), bs):
            out += model.predict(imgs[k:k + bs], classes=[0], half=True, verbose=False, **kw)
        return out

    def flush():
        idxs = [i for i, _ in batch]
        dets = [[_dets(r, 1.0, (0, 0)) for r in
                 predict(near, [cv2.resize(f, proxy, interpolation=cv2.INTER_AREA) for _, f in batch],
                         BATCH, imgsz=1280, conf=0.25)]]
        for (x0, y0, x1, y1), sc, bs, y_min in crops:
            imgs = [cv2.resize(f[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC) for _, f in batch]
            imgsz = (max(imgs[0].shape[:2]) + 31) // 32 * 32       # sin volver a reducir el recorte
            res = []
            for r in predict(far, imgs, bs, imgsz=imgsz, conf=0.1):
                b, c, k = _dets(r, to_proxy / sc, (x0 * to_proxy, y0 * to_proxy))
                # solo personas enteras de su franja (los que salen cortados por abajo son de otra franja)
                ok = (b[:, 3] < y1 * to_proxy - 3) & (to_court(foot_points(b, k), H)[:, 1] > y_min - 0.5)
                res.append((b[ok], c[ok], k[ok]))
            dets.append(res)
        for n, i in enumerate(idxs):
            parts = [d[n] for d in dets]
            boxes = np.concatenate([p[0] for p in parts])
            confs = np.concatenate([p[1] for p in parts])
            kps = np.concatenate([p[2] for p in parts])
            src = np.concatenate([[s] * len(p[0]) for s, p in enumerate(parts)]).astype(int)
            feet = foot_points(boxes, kps)
            # quitar duplicados entre pasadas (misma persona en varias): nos quedamos la más segura
            keep = np.ones(len(boxes), bool)
            for p in range(len(boxes)):
                for q in range(p + 1, len(boxes)):
                    if keep[p] and keep[q] and src[p] != src[q] and np.linalg.norm(feet[p] - feet[q]) < 15:
                        keep[q if confs[q] < confs[p] else p] = False
            court = to_court(feet, H)
            t = i / ANALYSIS_FPS
            for j in np.flatnonzero(keep):
                rows.append({"t": t, "conf": float(confs[j]), "src": int(src[j]),
                             "x1": boxes[j, 0], "y1": boxes[j, 1], "x2": boxes[j, 2], "y2": boxes[j, 3],
                             "fx": feet[j, 0], "fy": feet[j, 1], "cx": court[j, 0], "cy": court[j, 1],
                             "kp": kps[j].astype(np.float16).tobytes()})
        batch.clear()

    for i, frame in _frames(video, W, Hh, ANALYSIS_FPS, until):
        batch.append((i, frame))
        if len(batch) == BATCH:
            flush()
        if i % 1500 == 0:
            progress(f"  {i}/{total} frames ({100 * i / max(total, 1):.0f}%)")
    if batch:
        flush()
    df = pd.DataFrame(rows)
    df.to_parquet(out)
    # dónde se buscó a los del fondo: si luego cambia la calibración, se sabe si hay que repetirlo
    out.with_name("players_crops.json").write_text(json.dumps([c[0] for c in crops]))
    return df


def stale(md) -> bool:
    """¿Se detectó a los jugadores con una calibración que pone el fondo de la pista en otro sitio? Al
    corregir la calibración los pies se recolocan solos, pero los recortes ampliados del fondo se hicieron
    donde decía la calibración vieja: los de atrás se pierden."""
    p, c = md / "players_crops.json", md / "court.json"
    if not p.exists() or not c.exists():
        return False
    meta = json.loads((md / "meta.json").read_text())
    H = np.array(json.loads(c.read_text())["H_img_to_court"])
    now = [crop_box(H, meta["width"], meta["height"], yr) for yr, _, _ in FAR_CROPS]
    return bool(np.abs(np.array(now, float) - np.array(json.loads(p.read_text()), float)).max() > STALE_PX)


def keypoints(kp_bytes: bytes) -> np.ndarray:
    return np.frombuffer(kp_bytes, dtype=np.float16).reshape(17, 3).astype(np.float32)
