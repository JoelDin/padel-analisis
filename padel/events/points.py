"""Detección de puntos completa: en juego (cada 0,5 s) + golpes de saque + unión de saques repetidos.

1. Un clasificador por instante da P(se está jugando) (`rallies.segment` lo convierte en segmentos).
2. Un clasificador por golpe oído da P(este golpe es un saque): formación de saque, jugadores
   quietos antes, silencio previo…
3. Cada segmento se parte en los saques que tiene dentro (tras un silencio) y se descartan los
   trozos que no empiezan en un saque (bola que se pasan entre puntos).
4. Si la misma pareja vuelve a sacar desde el mismo lado, el saque anterior fue falta/let: se une.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from padel.events.features import player_frames
from padel.events.rallies import SegParams, segment
from padel.events.serve import merge_repeated_serves

HIT_MIN_Z = 5


def _window_means(pf: pd.DataFrame, t: np.ndarray, a: float, b: float) -> pd.DataFrame:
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


def hit_features(hits: pd.DataFrame, players: pd.DataFrame, pf: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rasgos de cada golpe oído para decidir si es un saque. Una fila por golpe con z >= HIT_MIN_Z."""
    h = hits[hits.z >= HIT_MIN_Z].reset_index(drop=True)
    ht, hz = h.t.to_numpy(), h.z.to_numpy()
    pf = player_frames(players) if pf is None else pf
    n = len(ht)
    idx = np.arange(n)
    X = pd.DataFrame({
        "t": ht, "z": hz,
        "since": np.where(idx > 0, ht - np.roll(ht, 1), 30).clip(0, 30),
        "since2": np.where(idx > 1, ht - np.roll(ht, 2), 30).clip(0, 30),
        "until": np.where(idx < n - 1, np.roll(ht, -1) - ht, 30).clip(0, 30),
        "z_next": np.where(idx < n - 1, np.roll(hz, -1), 0),
        "n_next3": np.searchsorted(ht, ht + 3) - idx - 1,
        "n_prev3": idx - np.searchsorted(ht, ht - 3),
        "n_prev6": idx - np.searchsorted(ht, ht - 6),
    })
    for name, (a, b) in {"b": (-1.6, -0.1), "a": (0.2, 1.8), "bb": (-4.0, -1.6)}.items():
        w = _window_means(pf, ht, a, b)
        X = pd.concat([X, w.add_prefix(name + "_")], axis=1)
    X["b_netmin"] = np.fmin(10 - X.b_near_front, X.b_far_front - 10)
    X["b_netdiff"] = ((X.b_far_front - 10) - (10 - X.b_near_front)).abs()
    return X


def serve_targets(rallies: list[dict], hf: pd.DataFrame) -> np.ndarray:
    """Golpes que son saques según las etiquetas: el primer golpe fuerte del punto y, si hubo falta
    de primer saque, el primero tras el silencio más largo dentro del punto (el segundo saque)."""
    ht, hz = hf.t.to_numpy(), hf.z.to_numpy()
    y = np.zeros(len(ht), bool)
    for r in rallies:
        s = r["start"]
        j = np.flatnonzero((ht >= s - 0.3) & (ht <= s + 1.0) & (hz >= 8))
        if not len(j):
            j = np.flatnonzero((ht >= s - 0.3) & (ht <= s + 1.0))
        if len(j):
            y[j[0]] = True
        if r.get("first_serve_fault"):
            k = np.flatnonzero((ht >= s) & (ht <= r["end"]))
            if len(k) > 1:
                y[k[int(np.argmax(np.diff(ht[k]))) + 1]] = True
    return y


@dataclass
class PointParams:
    seg: SegParams = field(default_factory=SegParams)
    serve_thr: float = 0.4        # P(saque) mínima
    serve_gap: float = 1.5        # silencio mínimo antes de un saque dentro de un segmento
    serve_cluster: float = 2.5    # candidatos más juntos que esto: el saque es el último
    drop_no_serve: bool = False   # descartar segmentos sin ningún saque
    merge_offset: float = 0.15    # ver merge_repeated_serves
    max_fault_dur: float = 9.0    # ver merge_repeated_serves
    lookback: float = 3.0         # buscar el saque hasta este tiempo antes del inicio del segmento
    orphan_thr: float = 0.7       # saque muy claro fuera de todo segmento: punto corto (saque + resto)
    orphan_chain: float = 2.5     # golpes encadenados tras ese saque (hueco máximo)
    continue_gap: float = 0.0     # trozo sin saque unido al anterior si los golpes se encadenan así (0 = no)


def detect_points(t: np.ndarray, prob: np.ndarray, hits: pd.DataFrame, hf: pd.DataFrame, p_serve: np.ndarray,
                  players: pd.DataFrame, p: PointParams = PointParams()) -> list[dict]:
    ht = hits.loc[hits.z >= HIT_MIN_Z, "t"].to_numpy()
    st = hf.t.to_numpy()
    pieces = []
    prev_b = -1e9
    for a, b in segment(t, prob, hits, p.seg):
        cand, lo, prev_b = [], max(a - p.lookback, prev_b + 0.5), b
        # el saque puede quedar algo antes de donde el clasificador cree que empieza el punto
        for i in np.flatnonzero((st >= lo) & (st <= b)):
            prev = ht[ht < st[i] - 0.05]
            gap = st[i] - prev[-1] if len(prev) else 99.0
            if p_serve[i] >= p.serve_thr and (gap >= p.serve_gap or a - 0.5 <= st[i] <= a + 0.5):
                if cand and st[i] - cand[-1] < p.serve_cluster:
                    cand[-1] = st[i]
                else:
                    cand.append(st[i])
        if not cand:
            if not p.drop_no_serve:
                pieces.append((a, b, False))
            continue
        if cand[0] > a + 0.5 and not p.drop_no_serve:
            cand[0] = min(cand[0], a + p.seg.pre)        # el segmento empieza antes: mantener su inicio
        for c, nxt in zip(cand, cand[1:] + [None]):
            if nxt is None:
                e = b
            else:
                hh = ht[(ht >= c) & (ht < nxt - 0.3)]
                e = hh[-1] + p.seg.post if len(hh) else c + 1.0
            pieces.append((float(c - p.seg.pre), float(e), True))
    for i in np.flatnonzero(p_serve >= p.orphan_thr):
        c = st[i]
        if any(a - 1.0 <= c <= b for a, b, _ in pieces):
            continue
        e = c
        for x in ht[ht > c]:
            if x - e > p.orphan_chain:
                break
            e = x
        pieces.append((float(c - p.seg.pre), float(e + p.seg.post), True))
    pieces.sort()
    # un trozo que no empieza en saque y al que se llega encadenando golpes es el mismo punto (globo,
    # bola de pared… durante los que el clasificador cree que no se juega)
    joined: list[list] = []
    for a, b, serve in pieces:
        if joined and not serve:
            prev_end = joined[-1][1] - p.seg.post
            chain = np.concatenate([[prev_end], ht[(ht > prev_end) & (ht < a + p.seg.pre + 0.05)], [a + p.seg.pre]])
            if np.diff(chain).max(initial=0) <= p.continue_gap:
                joined[-1][1] = max(joined[-1][1], b)
                continue
        joined.append([a, b])
    out = merge_repeated_serves([(a, b) for a, b in joined], players, min_offset=p.merge_offset,
                                max_fault_dur=p.max_fault_dur)
    for d in out:   # P(saque) del mejor candidato al inicio: sin saque probablemente es parte del punto anterior
        near = (st >= d["start"] - 0.5) & (st <= d["start"] + 1.0)
        d["p_serve"] = float(p_serve[near].max()) if near.any() else 0.0
    return out
