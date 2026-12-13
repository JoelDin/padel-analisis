"""Quién golpea: en cada golpe oído, qué jugador hace el gesto (la muñeca se mueve rápido).

Se analizan solo ventanas cortas alrededor de los golpes, a 30 fps y desde el original, con las
mismas pasadas que la detección de jugadores (cercano completo + mitad lejana ampliada).
"""

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from padel.perception.players import (FAR_CROPS, MODEL_DIR, FAR_MODEL, NEAR_MODEL, PROXY_W, _dets,
                                      crop_box, foot_points, to_court)
from padel.video import seek_input

WRISTS = (9, 10)
SHOULDERS = (5, 6)
HALF_WIN = 0.27        # s alrededor del golpe


def read_window(video: str, t0: float, dur: float, w: int, h: int) -> list[np.ndarray]:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda", "-t", f"{dur:.3f}",
           *seek_input(video, t0, dur), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (w * h * 3)
    return [np.frombuffer(raw, np.uint8, w * h * 3, k * w * h * 3).reshape(h, w, 3) for k in range(n)]


class HitterDetector:
    def __init__(self, court_json: Path, meta: dict):
        from ultralytics import YOLO

        self.near, self.far = YOLO(MODEL_DIR / NEAR_MODEL), YOLO(MODEL_DIR / FAR_MODEL)
        self.H = np.array(json.loads(court_json.read_text())["H_img_to_court"])
        self.W, self.Hh, self.fps = meta["width"], meta["height"], meta["fps"]
        (yr, sc, _) = FAR_CROPS[0]
        self.crop, self.sc, self.y_min = crop_box(self.H, self.W, self.Hh, yr), sc, yr[0]

    def people(self, frames: list[np.ndarray]) -> list[list[tuple[np.ndarray, np.ndarray]]]:
        """Por frame: lista de (keypoints 17x3 en px del proxy, posición en pista)."""
        to_proxy = PROXY_W / self.W
        near_imgs = [cv2.resize(f, (PROXY_W, int(round(self.Hh * to_proxy))), interpolation=cv2.INTER_AREA)
                     for f in frames]
        x0, y0, x1, y1 = self.crop
        far_imgs = [cv2.resize(f[y0:y1, x0:x1], None, fx=self.sc, fy=self.sc, interpolation=cv2.INTER_CUBIC)
                    for f in frames]
        imgsz = (max(far_imgs[0].shape[:2]) + 31) // 32 * 32
        out = []
        rn = self.near.predict(near_imgs, imgsz=1280, conf=0.25, classes=[0], half=True, verbose=False)
        rf = self.far.predict(far_imgs, imgsz=imgsz, conf=0.1, classes=[0], half=True, verbose=False)
        for a, b in zip(rn, rf):
            bn, _, kn = _dets(a, 1.0, (0, 0))
            bf, _, kf = _dets(b, to_proxy / self.sc, (x0 * to_proxy, y0 * to_proxy))
            ok = (bf[:, 3] < y1 * to_proxy - 3) & (to_court(foot_points(bf, kf), self.H)[:, 1] > self.y_min)
            boxes, kps = np.concatenate([bn, bf[ok]]), np.concatenate([kn, kf[ok]])
            court = to_court(foot_points(boxes, kps), self.H)
            inside = (court[:, 0] > -1.5) & (court[:, 0] < 11.5) & (court[:, 1] > -4) & (court[:, 1] < 24)
            out.append([(kps[j], court[j]) for j in np.flatnonzero(inside)])
        return out

    def swing_scores(self, video: str, t_hit: float) -> dict[str, float]:
        """Velocidad máxima de muñeca (en tallas de hombro/frame) por lado ('near'/'far') alrededor del golpe."""
        frames = read_window(video, t_hit - HALF_WIN, 2 * HALF_WIN, self.W, self.Hh)
        if len(frames) < 3:
            return {"near": 0.0, "far": 0.0}
        ppl = self.people(frames)
        best = {"near": 0.0, "far": 0.0}
        for k in range(1, len(ppl)):
            for kp, c in ppl[k]:
                side = "near" if c[1] <= 10 else "far"
                # mismo jugador en el frame anterior: el más cercano en pista
                prev = min(ppl[k - 1], key=lambda pc: np.linalg.norm(pc[1] - c), default=None)
                if prev is None or np.linalg.norm(prev[1] - c) > 1.0:
                    continue
                kp0 = prev[0]
                scale = np.linalg.norm(kp[SHOULDERS[0], :2] - kp[SHOULDERS[1], :2]) + \
                    np.linalg.norm(kp[5, :2] - kp[11, :2]) + 1e-3          # hombros + torso, en px
                for w in WRISTS:
                    if kp[w, 2] > 0.3 and kp0[w, 2] > 0.3:
                        v = np.linalg.norm(kp[w, :2] - kp0[w, :2]) / scale
                        best[side] = max(best[side], float(v))
        return best
