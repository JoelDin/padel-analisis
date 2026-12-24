"""Dónde acaba cada punto: qué golpes oídos son aún del punto y cuáles ya son de después (bola que se pasan, la
que se recoge, palmadas…).

La segmentación pone el final en el último golpe del tramo + un margen fijo, y muchas veces ese último golpe ya no
es del punto. Aquí un clasificador entrenado con los puntos etiquetados mira cada golpe (huecos con los de al
lado, fuerza, si después se sigue jugando, qué hacen los jugadores) y el punto se acorta hasta el último que sí
es; cuánto dura el punto después de ese golpe (bote, red, cristal) también se aprende. Nunca se alarga ni se quita
un punto, y el inicio no se toca.

Medido con validación cruzada en el partido etiquetado (scripts/eval_points.py), partiendo en 2, 3, 5 y 8 trozos.
"""

from dataclasses import dataclass
from multiprocessing import current_process

import numpy as np
import pandas as pd

from padel.events.features import window_means

HIT_MIN_Z = 5
AFTER_S = 10.0          # golpes de después de cada punto que se usan como ejemplo de «ya no es del punto»
SLACK = 0.1             # margen de la etiqueta de fin al decir si un golpe es del punto
SHORTEST = 2.0          # s que dura como poco un punto: el más corto de los 307 etiquetados, un saque sin respuesta, dura 1,8
MAX_TAIL = 2.5          # s que puede durar el punto después del último golpe
MIN_INSIDE = 0.35       # P de que el golpe sea del punto; por debajo de 0,5 porque cortar juego es peor que dejar de más
PROB_OFFSETS = (-2, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4)
PLAYER_WINDOWS = {"a": (-1, 0), "b": (0, 0.8), "c": (0.8, 1.8), "d": (1.8, 3.5), "e": (3.5, 6)}


def features(hits: pd.DataFrame, pf: pd.DataFrame, t_grid: np.ndarray, prob: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """(instantes, rasgos) de cada golpe oído. `prob`: P(en juego) en la rejilla. Falta `ts`, el tiempo desde
    que empezó el punto, que depende del punto."""
    h = hits[hits.z >= HIT_MIN_Z]
    t, z = h.t.to_numpy(float), h.z.to_numpy(float)
    n, i = len(t), np.arange(len(t))
    X = {"z": z}
    for k in (1, 2, 3):
        gap = t[k:] - t[:-k]
        far = np.full(min(k, n), 15.0)
        X[f"gap_prev{k}"], X[f"gap_next{k}"] = np.r_[far, gap].clip(0, 15), np.r_[gap, far].clip(0, 15)
        X[f"z_prev{k}"], X[f"z_next{k}"] = np.r_[np.zeros(len(far)), z[:-k]], np.r_[z[k:], np.zeros(len(far))]
    for w in (2, 4, 8):
        X[f"n_prev{w}"], X[f"n_next{w}"] = i - np.searchsorted(t, t - w), np.searchsorted(t, t + w) - i - 1
    lo, cs = np.searchsorted(t, t - 4), np.r_[0, np.cumsum(z)]
    X["z_rel"] = z / np.maximum((cs[i + 1] - cs[lo]) / (i + 1 - lo), 1e-6)
    for o in PROB_OFFSETS:
        X[f"p{o}"] = np.interp(t + o, t_grid, prob) if len(t_grid) else np.zeros(n)
    parts = [pd.DataFrame(X)] + [window_means(pf, t, a, b).add_prefix(f"{k}_") for k, (a, b) in PLAYER_WINDOWS.items()]
    return t, pd.concat(parts, axis=1)


@dataclass
class Rows:
    """Ejemplos para entrenar: golpes de dentro y de después de los puntos, y el último golpe de cada punto con lo
    que dura el punto después de él."""
    X: pd.DataFrame
    y: np.ndarray
    X_last: pd.DataFrame
    tail: np.ndarray


def training_rows(t: np.ndarray, X: pd.DataFrame, rallies: list[dict], labelled: np.ndarray) -> Rows:
    """`labelled`: golpes que caen en un tramo etiquetado. Un punto con `end_ok` falso no enseña nada: nadie ha dicho
    que acabe justo ahí."""
    R = sorted(rallies, key=lambda r: r["start"])
    if not len(R) or not len(t):
        return Rows(X.iloc[:0].assign(ts=0.0), np.zeros(0, bool), X.iloc[:0].assign(ts=0.0), np.zeros(0))
    a, b = np.array([r["start"] for r in R]), np.array([r["end"] for r in R])
    ok = np.array([r.get("end_ok", True) for r in R])
    k = np.searchsorted(a - 0.4, t) - 1
    use = (k >= 0) & labelled
    k = k.clip(0)
    X, inside = X.assign(ts=t - a[k]), t <= b[k] + SLACK
    use &= ok[k] & (t < b[k] + AFTER_S)
    last, tail = [], []
    for s, e in zip(a[ok], b[ok]):
        j = np.flatnonzero((t >= s - 0.05) & (t <= e + SLACK) & labelled)
        if len(j):
            last.append(j[-1])
            tail.append(min(e - t[j[-1]], MAX_TAIL))
    return Rows(X[use], inside[use], X.iloc[last], np.array(tail))


class EndModel:
    def __init__(self, rows: list[Rows]):
        from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline

        kw = dict(n_estimators=400, max_features=0.4, random_state=0, n_jobs=1 if current_process().daemon else 4)
        imputer = lambda: SimpleImputer(keep_empty_features=True)
        y = np.concatenate([np.zeros(0, bool), *(r.y for r in rows)])
        tail = np.concatenate([np.zeros(0), *(r.tail for r in rows)])
        self.ok = len(tail) >= 20 and 0 < y.sum() < len(y)     # con menos no se aprende nada: se deja como está
        if self.ok:
            self.inside = make_pipeline(imputer(), ExtraTreesClassifier(min_samples_leaf=3, **kw)).fit(
                pd.concat([r.X for r in rows]), y)
            self.tail = make_pipeline(imputer(), ExtraTreesRegressor(min_samples_leaf=5, **kw)).fit(
                pd.concat([r.X_last for r in rows]), tail)

    def adjust(self, points: list[dict], t: np.ndarray, X: pd.DataFrame) -> list[dict]:
        """Los puntos con el final corregido (solo se acortan)."""
        if not self.ok or not points or not len(t):
            return points
        cand = []
        for p in points:       # desde el saque bueno: las faltas de antes ya se sabe que son del punto
            a = max(p["start"], p.get("own_start", p["start"]))
            cand.append(np.flatnonzero((t >= a - 0.05) & (t <= p["end"])))
        idx = np.concatenate(cand).astype(int)
        if not len(idx):
            return points
        start = np.repeat([p["start"] for p in points], [len(c) for c in cand])
        x = X.iloc[idx].assign(ts=t[idx] - start)
        inside, tail = self.inside.predict_proba(x)[:, 1] >= MIN_INSIDE, self.tail.predict(x)
        out, k = [], 0
        for p, c in zip(points, cand):
            j = np.flatnonzero(inside[k:k + len(c)])
            if len(j):
                p = {**p, "end": float(min(p["end"], t[c[j[-1]]] + tail[k + j[-1]]))}
            k += len(c)
            out.append(p)
        return out


def lengthen(points: list[dict]) -> list[dict]:
    """Que ningún punto (contando desde su saque bueno) se quede en nada, sin pisar el siguiente."""
    out = []
    for p, q in zip(points, [*points[1:], None]):
        least = max(p["start"], p.get("own_start", p["start"])) + SHORTEST
        if q is not None:
            least = min(least, q["start"])
        out.append({**p, "end": max(p["end"], least)})
    return out
