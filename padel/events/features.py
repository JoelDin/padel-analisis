"""Features por instante (rejilla de 0,5 s) para decidir si se está jugando un punto.

Audio: golpes en ventanas alrededor del instante, tiempo desde el último y hasta el siguiente.
Jugadores: cuántos hay en pista, velocidad (m/s) y formación de saque.
"""

import numpy as np
import pandas as pd

STEP = 0.5
COURT_X = (-1.5, 11.5)
COURT_Y = (-4.0, 24.0)
WINDOWS = [(-1, 0), (0, 1), (-2, 2), (-4, 4), (-8, -4), (4, 8)]


def grid(duration: float) -> np.ndarray:
    return np.arange(0, duration, STEP)


def audio_features(t: np.ndarray, hits: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for zmin in (5, 10):
        ht = np.sort(hits.loc[hits.z >= zmin, "t"].to_numpy())
        for a, b in WINDOWS:
            out[f"h{zmin}_{a}_{b}"] = np.searchsorted(ht, t + b) - np.searchsorted(ht, t + a)
        i = np.searchsorted(ht, t)
        prev = np.where(i > 0, t - ht[np.maximum(i - 1, 0)], 30.0)
        nxt = np.where(i < len(ht), ht[np.minimum(i, len(ht) - 1)] - t, 30.0)
        out[f"since{zmin}"] = np.minimum(prev, 30.0)
        out[f"until{zmin}"] = np.minimum(nxt, 30.0)
    # fuerza media de los golpes cercanos
    ht, hz = hits["t"].to_numpy(), hits["z"].to_numpy()
    lo, hi = np.searchsorted(ht, t - 2), np.searchsorted(ht, t + 2)
    cs = np.concatenate([[0], np.cumsum(hz)])
    out["zmean_2"] = np.where(hi > lo, (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1), 0.0)
    return pd.DataFrame(out, index=t)


def player_frames(players: pd.DataFrame) -> pd.DataFrame:
    """Resumen por frame analizado: nº de jugadores por lado, formación de saque y velocidad media."""
    p = players[(players.cx.between(*COURT_X)) & (players.cy.between(*COURT_Y)) & (players.conf > 0.3)]
    rows = []
    prev = None
    for t, f in p.groupby("t", sort=True):
        near = f[f.cy <= 10]
        far = f[f.cy > 10]
        xy = f[["cx", "cy"]].to_numpy()
        # velocidad: emparejar cada jugador con el más cercano del frame anterior (mismo lado)
        speed = np.nan
        if prev is not None and t - prev[0] < 0.5 and len(xy) and len(prev[1]):
            d = np.linalg.norm(xy[:, None] - prev[1][None], axis=2).min(axis=1)
            speed = float(np.clip(d, 0, 3).mean() / (t - prev[0]))
        prev = (t, xy)
        near_back = near.cy.min() if len(near) else np.nan     # el más retrasado del lado cercano
        far_back = far.cy.max() if len(far) else np.nan
        serve_near = len(near) >= 1 and near_back < 0.8 and len(far) >= 1 and far_back > 15.5
        serve_far = len(far) >= 1 and far_back > 19.2 and len(near) >= 1 and near_back < 4.5
        rows.append({"t": t, "n_near": len(near), "n_far": len(far), "speed": speed,
                     "near_back": near_back, "far_back": far_back,
                     "near_front": near.cy.max() if len(near) else np.nan,
                     "far_front": far.cy.min() if len(far) else np.nan,
                     "serve_near": float(serve_near), "serve_far": float(serve_far)})
    return pd.DataFrame(rows).set_index("t")


def player_features(t: np.ndarray, pf: pd.DataFrame) -> pd.DataFrame:
    """Agrega los frames de jugadores en ventanas alrededor de cada instante de la rejilla."""
    s = pf.copy()
    s["serve"] = np.maximum(s.serve_near, s.serve_far)
    s["four"] = ((s.n_near >= 2) & (s.n_far >= 2)).astype(float)
    tt = s.index.to_numpy()
    out = {}
    cols = ["speed", "serve", "serve_near", "serve_far", "four", "near_back", "far_back", "near_front", "far_front"]
    cs = {c: np.concatenate([[0], np.cumsum(np.nan_to_num(s[c].to_numpy()))]) for c in cols}
    cnt = {c: np.concatenate([[0], np.cumsum(~np.isnan(s[c].to_numpy()))]) for c in cols}
    for a, b, name in [(-1, 1, "c"), (-4, -1, "p"), (1, 4, "f")]:
        lo, hi = np.searchsorted(tt, t + a), np.searchsorted(tt, t + b)
        for c in cols:
            n = cnt[c][hi] - cnt[c][lo]
            out[f"{c}_{name}"] = np.where(n > 0, (cs[c][hi] - cs[c][lo]) / np.maximum(n, 1), np.nan)
    return pd.DataFrame(out, index=t)


def labels_on_grid(t: np.ndarray, rallies: list[tuple[float, float]]) -> np.ndarray:
    y = np.zeros(len(t), bool)
    for a, b in rallies:
        y |= (t >= a) & (t <= b)
    return y
