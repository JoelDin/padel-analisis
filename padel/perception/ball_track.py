"""Seguimiento de LA bola del punto: la que golpea el sacador, aunque haya otras en la pista.

En cada fotograma el detector da varias candidatas (máximos locales del mapa de calor). Puede haber
bolas olvidadas en el suelo de puntos anteriores: no se mueven, así que una candidata que se queda en
el mismo sitio más de STATIC_S se marca como bola parada y se ignora en adelante.

La bola del punto se elige en el saque: la candidata en movimiento más cercana al sacador (el más
retrasado del lado que saca) en el momento del golpe. A partir de ahí se sigue con velocidad constante:
en cada fotograma, la candidata más cercana a la posición prevista dentro de una ventana que crece
mientras no se ve (la bola no salta de un sitio a otro). Las candidatas pegadas a un pie se descartan
(zapatillas fluorescentes), salvo que estén justo donde se espera la bola (un bote junto al pie). Si se pierde mucho rato, se recupera con la candidata en movimiento más cercana a
donde se perdió.
"""

import json
import subprocess
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from padel.config import MatchDir
from padel.perception.ball import infer, load_model
from padel.video import proxy_size_of, seek_input

THR = 0.3            # puntuación mínima de una candidata
MAX_CAND = 6
BATCH = 4            # fotogramas que se pasan juntos por el detector a 1280 (a 1920, de uno en uno: 4 no caben en 8 GB)
STATIC_PX = 4.0      # se considera la misma posición
STATIC_S = 0.5       # quieta más de esto → bola parada
GATE_PX = 40.0       # ventana de búsqueda con la bola vista en el fotograma anterior (crece al perderla)
LOST_S = 0.7         # tiempo sin verla tras el que se busca de nuevo en cualquier sitio
FOOT_PX = 14.0       # candidata pegada a un tobillo: probablemente una zapatilla (las hay amarillas)
TIGHT_PX = 12.0      # ...salvo que caiga justo donde la trayectoria dice que tiene que estar la bola


@dataclass
class Track:
    t: np.ndarray        # segundos (vídeo original)
    xy: np.ndarray       # (n, 2) píxeles del proxy (1280 de ancho); nan si no se sabe
    score: np.ndarray    # puntuación del detector (0 si es una posición prevista)
    state: list[str]     # "vista" | "prevista" | "perdida"


def candidates(prob: torch.Tensor, thr: float = THR, k: int = MAX_CAND) -> list[tuple[float, float, float]]:
    """Máximos locales del mapa de calor (B=1): [(x, y, score)] de mayor a menor."""
    p = prob[None, None]
    mx = F.max_pool2d(p, 9, stride=1, padding=4)
    peaks = ((p == mx) & (p >= thr))[0, 0].nonzero()
    if not len(peaks):
        return []
    s = prob[peaks[:, 0], peaks[:, 1]]
    order = torch.argsort(s, descending=True)[:k]
    return [(float(peaks[i, 1]), float(peaks[i, 0]), float(s[i])) for i in order]


def _frames(video: str, t0: float, dur: float, size: tuple[int, int]):
    W, H = size
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-hwaccel", "cuda", "-threads", "2",
           "-t", f"{dur:.3f}", *seek_input(video, t0, dur), "-map", "0:v:0", "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=W * H * 3 * 2)
    try:
        while True:
            buf = proc.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                if proc.wait():
                    raise RuntimeError(f"no se pudo leer el vídeo en el minuto {t0 / 60:.0f}: ¿se ha desconectado el disco?")
                break
            yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    finally:
        proc.kill()
        proc.stdout.close()
        proc.wait()


def detect_window(md: MatchDir, t0: float, t1: float, model=None) -> tuple[np.ndarray, list[list[tuple]]]:
    """Candidatas (en píxeles del proxy) de cada fotograma entre t0 y t1 (solo se guardan 3 fotogramas en memoria)."""
    fps = json.loads((md / "meta.json").read_text())["fps"]
    t0 = max(0.0, t0)
    model = model or load_model()
    device = next(model.parameters()).device
    w, h = proxy_size_of(md)
    z = getattr(model, "width", w) / w                    # el modelo puede mirar con más resolución que el proxy
    size = (round(w * z), round(h * z / 2) * 2)
    n = BATCH if z <= 1 else 1
    buf, batch, cands = [], [], []

    def run():
        for p in infer(model, torch.stack(batch)):
            cands.append([(x / z, y / z, s) for x, y, s in candidates(p)])
        batch.clear()

    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16):
        for f in _frames(md.match.video, t0, t1 - t0, size):
            # cada fotograma se pasa a la GPU una sola vez (BGR → RGB, [0,1]); lo mismo que to_tensor
            g = torch.from_numpy(f.copy()).to(device).flip(2).permute(2, 0, 1).float() / 255.0
            buf = (buf + [g])[-3:]
            if len(buf) < 3:
                continue
            batch.append(torch.cat(buf))
            if len(batch) == n:
                run()
        if batch:
            run()
    if not buf:
        raise RuntimeError(f"no se pudo leer el vídeo en el segundo {t0:.0f}: ¿está conectado el disco?")
    # la salida i corresponde al fotograma central (i + 1)
    t = t0 + (np.arange(len(cands)) + 1) / fps
    return t, cands


def _server_box(players: pd.DataFrame, t_serve: float, near: bool) -> np.ndarray | None:
    """Caja (x1, y1, x2, y2) del sacador: el más retrasado del lado que saca, justo antes del golpe."""
    w = players[(players.t >= t_serve - 0.4) & (players.t <= t_serve + 0.15) & (players.conf > 0.3)]
    w = w[w.cy <= 10] if near else w[w.cy > 10]
    if not len(w):
        return None
    row = w.loc[w.cy.idxmin()] if near else w.loc[w.cy.idxmax()]
    return row[["x1", "y1", "x2", "y2"]].to_numpy(float)


def _dist_to_box(xy, box) -> float:
    dx = max(box[0] - xy[0], 0, xy[0] - box[2])
    dy = max(box[1] - xy[1], 0, xy[1] - box[3])
    return float(np.hypot(dx, dy))


def _near_foot(x: float, y: float, feet: np.ndarray | None) -> bool:
    return feet is not None and len(feet) > 0 and bool((np.hypot(feet[:, 0] - x, feet[:, 1] - y) < FOOT_PX).any())


def feet_at(players: pd.DataFrame, t: np.ndarray) -> list[np.ndarray]:
    """Tobillos visibles (píxeles del proxy) del fotograma de jugadores más cercano a cada instante."""
    from padel.perception.players import L_ANKLE, R_ANKLE, keypoints

    w = players[(players.t >= t[0] - 0.2) & (players.t <= t[-1] + 0.2)] if len(t) else players.iloc[:0]
    by_t = {}
    for tt, g in w.groupby("t"):
        pts = []
        for kp in g.kp:
            k = keypoints(kp)
            pts += [k[a, :2] for a in (L_ANKLE, R_ANKLE) if k[a, 2] > 0.3]
        by_t[tt] = np.array(pts).reshape(-1, 2)
    ts = np.array(sorted(by_t))
    if not len(ts):
        return [None] * len(t)
    idx = np.abs(ts[None, :] - t[:, None]).argmin(axis=1)
    return [by_t[ts[i]] for i in idx]


def follow(t: np.ndarray, cands: list[list[tuple]], t_serve: float, server_box: np.ndarray | None,
           feet: list[np.ndarray | None] | None = None) -> Track:
    feet = feet or [None] * len(t)
    n = len(t)
    fps = 1 / np.median(np.diff(t)) if n > 1 else 30.0
    xy = np.full((n, 2), np.nan)
    score = np.zeros(n)
    state = ["perdida"] * n
    # bolas paradas: candidatas que repiten sitio durante STATIC_S
    static: list[np.ndarray] = []
    run: dict[tuple[int, int], int] = {}
    moving: list[list[tuple]] = []
    for c in cands:
        keep, seen = [], {}
        for x, y, s in c:
            p = np.array([x, y])
            if any(np.hypot(*(p - q)) < STATIC_PX for q in static):
                continue
            key = (int(x // STATIC_PX), int(y // STATIC_PX))
            near = [k for k in run if abs(k[0] - key[0]) <= 1 and abs(k[1] - key[1]) <= 1]
            cnt = max([run[k] for k in near], default=0) + 1
            seen[key] = cnt
            if cnt > STATIC_S * fps:
                static.append(p)
                continue
            keep.append((x, y, s))
        run = seen
        moving.append(keep)

    i0 = int(np.searchsorted(t, t_serve))
    if i0 >= n:
        return Track(t, xy, score, state)
    # bola del saque: la candidata más cercana al sacador en torno al golpe
    best = None
    for i in range(max(0, i0 - 3), min(n, i0 + 4)):
        for x, y, s in moving[i]:
            if _near_foot(x, y, feet[i]):
                continue
            d = _dist_to_box((x, y), server_box) if server_box is not None else 0.0
            if best is None or (d, -s) < (best[0], -best[3]):
                best = (d, i, (x, y), s)
    if best is None or (server_box is not None and best[0] > 120):
        return Track(t, xy, score, state)
    _, i, p, s = best
    xy[i], score[i], state[i] = p, s, "vista"
    pos, vel, last_seen = np.array(p), np.zeros(2), i
    for j in range(i + 1, n):
        gap = j - last_seen
        pred = pos + vel * gap
        gate = GATE_PX * (1 + 0.5 * (gap - 1))
        options = [(np.hypot(x - pred[0], y - pred[1]), x, y, s) for x, y, s in moving[j]]
        options = [o for o in options if o[0] <= gate and (o[0] <= TIGHT_PX or not _near_foot(o[1], o[2], feet[j]))]
        if not options and gap > LOST_S * fps:      # perdida: la que esté más cerca de donde se vio por última vez
            options = [(np.hypot(x - pos[0], y - pos[1]), x, y, s) for x, y, s in moving[j]
                       if not _near_foot(x, y, feet[j])]
        if options:
            _, x, y, s = min(options)
            new = np.array([x, y])
            vel = (new - pos) / gap if gap <= 3 else np.zeros(2)
            pos, last_seen = new, j
            xy[j], score[j], state[j] = new, s, "vista"
        elif gap <= 3:
            xy[j], state[j] = pred, "prevista"
    return Track(t, xy, score, state)


def track_point(md: MatchDir, point: dict, players: pd.DataFrame, hits: np.ndarray, model=None) -> Track:
    """Bola del punto desde el saque hasta un poco después del final."""
    t0, t1 = point["start"] - 0.5, point["end"] + 1.0
    t, cands = detect_window(md, t0, t1, model)
    h = hits[(hits >= point["start"] - 0.3) & (hits <= point["start"] + 2.0)]
    t_serve = float(h[0]) if len(h) else point["start"] + 0.5
    box = _server_box(players, t_serve, bool(point.get("near", True)))
    return follow(t, cands, t_serve, box, feet_at(players, t))
