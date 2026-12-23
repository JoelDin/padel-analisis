"""Segmentación de puntos (rallies) y su evaluación contra etiquetas.

v1: solo audio. Se agrupan los golpes cuyo hueco es menor que `max_gap`; un grupo con al menos
`min_hits` golpes (por encima de `min_z`) es un punto. El inicio es el primer golpe (el saque)
y el fin el último golpe más un margen para el bote final.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RallyParams:
    min_z: float = 8.0
    max_gap: float = 4.0
    min_hits: int = 3
    pre: float = 0.3          # el saque suele empezar un poco antes del primer golpe (bote previo)
    post: float = 1.0
    min_dur: float = 1.5


def detect_rallies(hits: pd.DataFrame, p: RallyParams = RallyParams(), t_min: float = 0.0,
                   t_max: float = float("inf")) -> list[tuple[float, float]]:
    t = hits.loc[(hits.z >= p.min_z) & (hits.t >= t_min) & (hits.t <= t_max), "t"].to_numpy()
    if len(t) == 0:
        return []
    groups, cur = [], [t[0]]
    for x in t[1:]:
        if x - cur[-1] <= p.max_gap:
            cur.append(x)
        else:
            groups.append(cur)
            cur = [x]
    groups.append(cur)
    out = []
    for g in groups:
        if len(g) >= p.min_hits and g[-1] - g[0] >= p.min_dur:
            out.append((g[0] - p.pre, g[-1] + p.post))
    return out


def _iou(a, b) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def evaluate(pred: list[tuple[float, float]], truth: list[tuple[float, float]], min_iou: float = 0.3) -> dict:
    """Emparejamiento voraz por IoU. Devuelve precisión, recall, F1 y error medio de inicio/fin."""
    pairs = sorted(((_iou(p, t), i, j) for i, p in enumerate(pred) for j, t in enumerate(truth)
                    if _iou(p, t) >= min_iou), reverse=True)
    used_p, used_t, matches = set(), set(), []
    for _, i, j in pairs:
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            matches.append((i, j))
    tp = len(matches)
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(truth) if truth else 0.0
    ds = [pred[i][0] - truth[j][0] for i, j in matches]
    de = [pred[i][1] - truth[j][1] for i, j in matches]
    # cobertura en tiempo: cuánto del tiempo de juego real queda dentro del recorte y cuánto sobra
    inter = sum(max(0.0, min(p[1], t[1]) - max(p[0], t[0])) for p in pred for t in truth)
    return {
        "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "tp": tp, "n_pred": len(pred), "n_true": len(truth),
        "start_err_med": float(np.median(ds)) if ds else None, "start_abs_med": float(np.median(np.abs(ds))) if ds else None,
        "end_err_med": float(np.median(de)) if de else None, "end_abs_med": float(np.median(np.abs(de))) if de else None,
        "time_recall": inter / sum(t[1] - t[0] for t in truth) if truth else 0.0,
        "time_precision": inter / sum(p[1] - p[0] for p in pred) if pred else 0.0,
        "missed": [truth[j] for j in range(len(truth)) if j not in used_t],
        "false": [pred[i] for i in range(len(pred)) if i not in used_p],
        "matches": matches,
    }


# ── v2: clasificador por instante + segmentación ────────────────────
@dataclass
class SegParams:
    threshold: float = 0.5
    fill_gap: float = 2.0       # huecos menores se rellenan (globos, bola parada un momento)
    min_dur: float = 2.0
    pre: float = 0.15           # el inicio se ajusta al golpe de saque
    post: float = 0.8


def segment(t: np.ndarray, prob: np.ndarray, hits: pd.DataFrame, p: SegParams = SegParams()) -> list[tuple[float, float]]:
    on = prob >= p.threshold
    segs, start = [], None
    for ti, o in zip(t, on):
        if o and start is None:
            start = ti
        elif not o and start is not None:
            segs.append([start, ti])
            start = None
    if start is not None:                       # se acaba el vídeo a mitad de punto
        segs.append([start, t[-1]])
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= p.fill_gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    ht = hits.loc[hits.z >= 5, "t"].to_numpy()
    out = []
    for a, b in merged:
        inside = ht[(ht >= a - 1.0) & (ht <= b + 0.5)]
        if len(inside):                      # inicio en el saque, fin tras el último golpe
            a, b = inside[0] - p.pre, inside[-1] + p.post
        if b - a >= p.min_dur:
            out.append((float(a), float(b)))
    return out


def split_on_silence(segs: list[tuple[float, float]], hits: pd.DataFrame, gap: float = 3.5,
                     p: SegParams = SegParams()) -> list[tuple[float, float]]:
    """Parte un segmento donde hay un silencio largo entre golpes: en juego la bola no tarda tanto en
    volver a sonar, así que lo de después es otro saque (punto nuevo o segundo saque; los segundos
    saques se vuelven a unir después mirando desde qué lado se saca)."""
    ht = hits.loc[hits.z >= 5, "t"].to_numpy()
    out = []
    for a, b in segs:
        inside = ht[(ht >= a) & (ht <= b)]
        cuts = [i + 1 for i in range(len(inside) - 1) if inside[i + 1] - inside[i] > gap]
        bounds = [0] + cuts + [len(inside)]
        if len(inside) == 0 or not cuts:
            out.append((a, b))
            continue
        for k, (i, j) in enumerate(zip(bounds, bounds[1:])):
            s = a if k == 0 else inside[i] - p.pre
            e = b if j == len(inside) else inside[j - 1] + p.post
            out.append((float(s), float(e)))
    return out

