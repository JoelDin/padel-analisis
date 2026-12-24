"""Lo que se mira en cada instante para encontrar los puntos.

Audio: golpes en ventanas alrededor del instante, tiempo desde el último y hasta el siguiente.
Jugadores: a qué distancia de la red está cada pareja, velocidad y formación de saque. Las distancias no van en
metros sino en proporción a cómo se mueven los jugadores en ese mismo vídeo (0 = lo más cerca que juegan de la red,
1 = el fondo): los metros del fondo salen distintos según dónde esté la cámara y cómo de fina sea la calibración.
"""

import numpy as np
import pandas as pd

STEP = 0.5
COURT_X = (-1.5, 11.5)
COURT_Y = (-5.0, 25.0)
WINDOWS = [(-1, 0), (0, 1), (-2, 2), (-4, 4), (-8, -4), (4, 8)]


def grid(duration: float) -> np.ndarray:
    return np.arange(0, max(0.0, duration), STEP)


def audio_features(t: np.ndarray, hits: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for zmin in (5, 10):
        ht = np.sort(hits.loc[hits.z >= zmin, "t"].to_numpy())
        for a, b in WINDOWS:
            out[f"h{zmin}_{a}_{b}"] = np.searchsorted(ht, t + b) - np.searchsorted(ht, t + a)
        i = np.searchsorted(ht, t)
        prev = np.where(i > 0, t - ht[np.maximum(i - 1, 0)], 30.0) if len(ht) else np.full(len(t), 30.0)
        nxt = np.where(i < len(ht), ht[np.minimum(i, len(ht) - 1)] - t, 30.0) if len(ht) else np.full(len(t), 30.0)
        out[f"since{zmin}"] = np.minimum(prev, 30.0)
        out[f"until{zmin}"] = np.minimum(nxt, 30.0)
    # fuerza media de los golpes cercanos
    ht, hz = hits["t"].to_numpy(), hits["z"].to_numpy()
    lo, hi = np.searchsorted(ht, t - 2), np.searchsorted(ht, t + 2)
    cs = np.concatenate([[0], np.cumsum(hz)])
    out["zmean_2"] = np.where(hi > lo, (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1), 0.0)
    return pd.DataFrame(out, index=t)


def _speed(ts: np.ndarray, first: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Velocidad media (m/s) por fotograma, emparejando cada jugador con el más cercano del fotograma anterior."""
    speed, ends = np.full(len(ts), np.nan), np.r_[first[1:], len(xy)]
    for k in range(1, len(ts)):
        dt = ts[k] - ts[k - 1]
        if dt < 0.5:
            d = xy[first[k]:ends[k], None] - xy[None, first[k - 1]:ends[k - 1]]
            speed[k] = np.minimum(np.sqrt((d * d).sum(axis=2)).min(axis=1), 3).mean() / dt
    return speed


def player_frames(players: pd.DataFrame) -> pd.DataFrame:
    """Resumen por fotograma analizado. De cada lado (N = cercano a la cámara, F = lejano): cuántos hay (c), distancia
    a la red del más adelantado (f) y del más retrasado (b), y la x de cada uno (fx, bx). Y la velocidad media."""
    p = players[players.cx.between(*COURT_X) & players.cy.between(*COURT_Y) & (players.conf > 0.3)]
    p = p.sort_values("t", kind="stable")
    tt, cx, cy = (p[c].to_numpy(float) for c in ("t", "cx", "cy"))
    ts, first = np.unique(tt, return_index=True)
    n, fr = len(ts), np.searchsorted(ts, tt)
    out = {}
    for name, side, d in (("N", cy <= 10, 10 - cy), ("F", cy > 10, cy - 10)):
        i = np.flatnonzero(side)
        i = i[np.lexsort((d[i], fr[i]))]                 # por fotograma y, dentro, del más adelantado al más retrasado
        f, a = np.unique(fr[i], return_index=True)
        b = np.r_[a[1:], len(i)][:len(a)] - 1
        front, back = d[i[a]], d[i[b]]
        lo, hi = (np.quantile(front, 0.15), np.quantile(back, 0.80)) if len(f) else (0.0, 1.0)
        count = np.bincount(fr[side], minlength=n)
        cols = {"f": front, "b": back, "fx": cx[i[a]], "bx": cx[i[b]]}
        for c, v in cols.items():
            v = v if c.endswith("x") else ((v - lo) / max(hi - lo, 1.0)).clip(-0.6, 1.8)
            out[name + c] = np.full(n, np.nan)
            out[name + c][f] = v
            if c in ("f", "fx"):                         # con uno solo no se sabe si es el de la red o el del fondo
                out[name + c][count < 2] = np.nan
        out[name + "c"] = count.astype(float)
    return pd.DataFrame({**out, "speed": _speed(ts, first, np.c_[cx, cy])}, index=pd.Index(ts, name="t"))


def window_means(pf: pd.DataFrame, t: np.ndarray, a: float, b: float) -> pd.DataFrame:
    """Media de cada columna entre t+a y t+b, para cada t."""
    tt = pf.index.to_numpy()
    cols = list(pf.columns)
    vals = pf.to_numpy(dtype=float)
    ok = ~np.isnan(vals)
    cs = np.vstack([np.zeros(len(cols)), np.cumsum(np.nan_to_num(vals), axis=0)])
    cn = np.vstack([np.zeros(len(cols)), np.cumsum(ok, axis=0)])
    lo, hi = np.searchsorted(tt, t + a), np.searchsorted(tt, t + b)
    n = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan)
    return pd.DataFrame(m, columns=cols)


def by_role(w: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Lo mismo visto desde la pareja que tiene a alguien en la red (S, la que sacaría) y la otra (R), para que dé
    igual de qué lado de la cámara se saque. Devuelve también si S es el lado cercano."""
    near = (w.Nf.fillna(0.5) <= w.Ff.fillna(0.5)).to_numpy()
    o = {}
    for c in ("f", "b", "bx", "fx"):
        a, b = w["N" + c].to_numpy(), w["F" + c].to_numpy()
        o["S" + c], o["R" + c] = np.where(near, a, b), np.where(near, b, a)
    out = pd.DataFrame({c: o[c] for c in ("Sf", "Rf", "Sb", "Rb")})
    for c in ("Sbx", "Sfx", "Rbx", "Rfx"):               # a izquierda o a derecha de la línea central da igual
        out[c + "off"] = np.abs(o[c] - 5)
    out["diag"] = (o["Sbx"] - 5) * (o["Sfx"] - 5)
    out["gap"] = o["Rf"] - o["Sf"]
    out["form"] = out.gap + out.Rb.clip(upper=1) + out.Sb.clip(upper=1)
    out["speed"], out["Nc"], out["Fc"] = w.speed, w.Nc, w.Fc
    return out, near


def formation(pf: pd.DataFrame, t: np.ndarray) -> pd.DataFrame:
    """Cuánto rato llevan colocados para sacar (uno en la red, su compañero y los dos que restan en el fondo), si se
    deshace después, y cuánto se mueve el del fondo antes y después."""
    tt, o = pf.index.to_numpy(), {}
    at = lambda x: np.searchsorted(tt, x)
    for s, r in ("NF", "FN"):
        ok = ((pf[s + "f"] < 0.35) & (pf[s + "b"] > 0.7) & (pf[r + "f"] > 0.5)).to_numpy(float)
        cs = np.r_[0, np.cumsum(ok)]
        for name, (a, b) in {"p2": (-2, 0), "p5": (-5, 0), "n2": (0.6, 2.6)}.items():
            i, j = at(t + a), at(t + b)
            o[s + name] = (cs[j] - cs[i]) / np.maximum(j - i, 1)
        for name, (a, b) in {"p": (-1.5, 0), "n": (0.3, 1.8)}.items():
            y, x = (np.r_[pf[s + c].to_numpy(), np.nan] for c in ("b", "bx"))
            i, j = (np.minimum(at(t + k), max(len(tt) - 1, 0)) for k in (a, b))
            o[s + name + "dy"], o[s + name + "dx"] = y[j] - y[i], np.abs(x[j] - x[i])
    near = o["Np2"] >= o["Fp2"]
    return pd.DataFrame({"form_" + c: np.where(near, o["N" + c], o["F" + c])
                         for c in ("p2", "p5", "n2", "pdy", "pdx", "ndy", "ndx")})


def grid_features(t: np.ndarray, hits: pd.DataFrame, pf: pd.DataFrame) -> pd.DataFrame:
    """Rasgos de cada instante de la rejilla para decidir si se está jugando."""
    parts = [audio_features(t, hits).reset_index(drop=True)]
    for name, (a, b) in {"c": (-1, 1), "p": (-4, -1), "f": (1, 4), "ff": (4, 8), "pp": (-8, -4)}.items():
        parts.append(by_role(window_means(pf, t, a, b))[0].add_prefix(name + "_"))
    return pd.concat([*parts, formation(pf, t)], axis=1)


def labels_on_grid(t: np.ndarray, rallies: list[tuple[float, float]]) -> np.ndarray:
    y = np.zeros(len(t), bool)
    for a, b in rallies:
        y |= (t >= a) & (t <= b)
    return y
