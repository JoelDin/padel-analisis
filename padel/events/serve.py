"""Quién saca cada punto, a partir de la posición de los jugadores justo antes del saque.

Formación de saque: el sacador detrás de su línea de fondo (y≈0 en el lado cercano, y≈20 en el
lejano) y su compañero cerca de la red; los dos que restan, al fondo. Así que el lado que saca es
el que tiene un jugador en la red. Se mira la ventana de ~1,5 s antes del primer golpe del punto.

Lado → pareja: en un set no se cambia de lado (o se cambia en juegos impares, según las reglas);
con la pareja que sacó primero y el lado desde el que sacó, se sabe quién está en cada lado.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from padel.events.features import COURT_X, COURT_Y

WINDOW = (-1.5, 0.1)   # respecto al golpe de saque


@dataclass
class ServeObs:
    t: float
    p_near: float          # P(saca el lado cercano a la cámara)
    near_net: float        # distancia (m) a la red del más adelantado del lado cercano
    far_net: float


def _on_court(players: pd.DataFrame, a: float, b: float) -> pd.DataFrame:
    """Gente en la pista entre a y b (s)."""
    w = players[(players.t >= a) & (players.t <= b)]
    return w[w.cx.between(*COURT_X) & w.cy.between(*COURT_Y) & (w.conf > 0.3)]


def serve_side(players: pd.DataFrame, t_serve: float) -> ServeObs:
    w = _on_court(players, t_serve + WINDOW[0], t_serve + WINDOW[1])
    # distancia a la red del jugador más adelantado de cada lado (por frame): pequeña en el lado que saca
    near_net = (10 - w[w.cy <= 10].groupby("t").cy.max())
    far_net = (w[w.cy > 10].groupby("t").cy.min() - 10)
    nn = float(near_net.median()) if len(near_net) else np.nan
    fn = float(far_net.median()) if len(far_net) else np.nan
    if np.isnan(nn) and np.isnan(fn):
        return ServeObs(t_serve, 0.5, nn, fn)
    nn = 6.0 if np.isnan(nn) else nn
    fn = 6.0 if np.isnan(fn) else fn
    # el compañero del sacador está a ~1-3 m de la red; los que restan, a ~7-10 m
    p = 1 / (1 + np.exp(-(fn - nn) / 0.8))
    return ServeObs(t_serve, float(p), nn, fn)


def side_of_team(first_team: str, first_obs: ServeObs) -> dict[str, str]:
    """{'A': 'near'|'far', 'B': ...} al empezar el partido."""
    first_side = "near" if first_obs.p_near >= 0.5 else "far"
    other_side = "far" if first_side == "near" else "near"
    return {first_team: first_side, ("B" if first_team == "A" else "A"): other_side}


CENTER_X = 5.0          # línea central de saque


def server_x(players: pd.DataFrame, t_serve: float, near: bool, window: tuple[float, float] = (-0.6, -0.05)) -> float:
    """Posición x (m) del sacador: el más retrasado del lado que saca, justo antes de golpear (antes
    de eso suele estar caminando a su sitio)."""
    w = _on_court(players, t_serve + window[0], t_serve + window[1])
    s = w[w.cy <= 10] if near else w[w.cy > 10]
    if not len(s):
        return np.nan
    deepest = s.loc[s.groupby("t").cy.idxmin()] if near else s.loc[s.groupby("t").cy.idxmax()]
    return float(deepest.cx.median())


def merge_repeated_serves(segs: list[tuple[float, float]], players: pd.DataFrame,
                          min_offset: float = 0.15, max_fault_dur: float = 7.0,
                          max_wait: float = 13.0) -> list[dict]:
    """Cada saque sale del lado contrario al anterior. Si la misma pareja vuelve a sacar desde el mismo
    lado, el saque anterior no acabó en punto (falta, red…): se olvida y se une al siguiente, las veces
    que haga falta. Solo se fusiona cuando la posición está clara (a más de `min_offset` m del centro)
    y el saque anterior duró poco (`max_fault_dur`): una falta es el saque y, como mucho, un intento
    de resto; si duró más, fue un punto jugado y lo que falla es que se perdió un saque por medio. Tampoco si
    pasan más de `max_wait` s de un saque al otro: el segundo se saca enseguida (en los partidos de prueba, entre 4 y
    12,5 s después), y con más tiempo lo que se unía eran puntos distintos: uno corto y el siguiente.

    Se saca pegado a la línea central, a un lado o al otro, así que el lado es la x del sacador
    respecto a la línea central.
    """
    info = []
    for a, b in segs:
        p_near = serve_side(players, a + 0.15).p_near
        near = p_near >= 0.5
        info.append({"start": a, "end": b, "near": near, "p_near": p_near, "x": server_x(players, a + 0.15, near),
                     "own_start": a, "repeats": 0})
    for i in info:
        off = i["x"] - CENTER_X
        i["half"] = None if np.isnan(off) or abs(off) < min_offset else bool(off > 0)
    out: list[dict] = []
    for i in info:
        prev = out[-1] if out else None
        if (prev is not None and prev["near"] == i["near"] and prev["half"] is not None
                and prev["half"] == i["half"] and prev["end"] - prev["own_start"] <= max_fault_dur
                and i["start"] - prev["own_start"] <= max_wait):
            i = {**i, "start": prev["start"], "repeats": prev["repeats"] + 1}
            out[-1] = i
        else:
            out.append(i)
    return out
