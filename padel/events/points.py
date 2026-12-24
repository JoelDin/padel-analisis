"""Del sonido y los jugadores a la lista de puntos.

1. Un clasificador por instante da P(se está jugando) y otro por golpe oído da P(este golpe es un saque): formación
   de saque, jugadores quietos antes, silencio previo, quién sube a la red después…
2. `decode` busca el reparto de puntos más probable de todo el partido: cada punto empieza en un golpe (su saque) y
   acaba en otro, y lo que queda dentro y fuera tiene que cuadrar con P(se está jugando). Se decide todo a la vez en
   lugar de ir cortando por umbrales, así que un saque dudoso se acepta si lo de alrededor lo pide.
3. Si la misma pareja vuelve a sacar enseguida desde el mismo lado, el saque anterior fue falta o let: se une.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from padel.events.features import by_role, formation, player_frames, window_means
from padel.events.serve import merge_repeated_serves

HIT_MIN_Z = 5
STRONG_Z = 10
AWAY = 12.0             # s: huecos más largos que esto dan igual


def heard(hits: pd.DataFrame) -> pd.DataFrame:
    return hits[hits.z >= HIT_MIN_Z].sort_values("t").reset_index(drop=True)


def _silence(t: np.ndarray, strong: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tiempo hasta el golpe fuerte anterior y el siguiente."""
    if not len(strong):
        return np.full(len(t), AWAY), np.full(len(t), AWAY)
    i, j = np.searchsorted(strong, t - 0.02), np.searchsorted(strong, t + 0.02)
    before = np.where(i > 0, t - strong[np.maximum(i - 1, 0)], AWAY)
    after = np.where(j < len(strong), strong[np.minimum(j, len(strong) - 1)] - t, AWAY)
    return before.clip(0, AWAY), after.clip(0, AWAY)


def hit_features(hits: pd.DataFrame, players: pd.DataFrame, pf: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rasgos de cada golpe oído para decidir si es un saque. Una fila por golpe con z >= HIT_MIN_Z."""
    h = heard(hits)
    t, z = h.t.to_numpy(float), h.z.to_numpy(float)
    pf = player_frames(players) if pf is None else pf
    n, i = len(t), np.arange(len(t))
    X = {"t": t, "z": z, "z_rel": z / pd.Series(z).rolling(41, center=True, min_periods=1).median().to_numpy()}
    for k in (1, 2, 3):
        gap, far = t[k:] - t[:-k], np.full(min(k, n), AWAY)
        X[f"gap_prev{k}"], X[f"gap_next{k}"] = np.r_[far, gap].clip(0, AWAY), np.r_[gap, far].clip(0, AWAY)
    X["z_prev"], X["z_next"] = np.r_[0.0, z][:n], np.r_[z[1:], 0.0][:n]
    X["quiet_prev"], X["quiet_next"] = _silence(t, t[z >= STRONG_Z])
    for w in (3, 6, 10):
        X[f"n_prev{w}"], X[f"n_next{w}"] = i - np.searchsorted(t, t - w), np.searchsorted(t, t + w) - i - 1
    parts, W = [pd.DataFrame(X)], {}
    for name, (a, b) in {"b": (-1.0, -0.05), "bb": (-3, -1), "a": (0.3, 1.2), "aa": (1.2, 2.6)}.items():
        W[name] = window_means(pf, t, a, b)
        role, side = by_role(W[name])
        near = side if name == "b" else near
        parts.append(role.add_prefix(name + "_"))
    before, moved = parts[1], {}
    for name in ("a", "aa", "bb"):          # la pareja que sacaría, luego (el que saca sube a la red) y un poco antes
        for c in ("f", "b"):
            N, F = W[name]["N" + c], W[name]["F" + c]
            moved[f"{name}_S0{c}"] = np.where(near, N, F) - before["b_S" + c]
            moved[f"{name}_R0{c}"] = np.where(near, F, N) - before["b_R" + c]
    return pd.concat([*parts, pd.DataFrame(moved, index=before.index), formation(pf, t)], axis=1)


def serve_targets(rallies: list[dict], hf: pd.DataFrame) -> np.ndarray:
    """Golpes que son saques según las etiquetas: el primer golpe fuerte del punto y, si hubo falta de primer saque,
    el segundo (`second`, si se sabe a qué hora fue)."""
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
            k = second_serve(r, hf)
            if k is not None:
                y[k] = True
    return y


def second_serve(r: dict, hf: pd.DataFrame) -> int | None:
    """El golpe del segundo saque de un punto con falta: viene tras un rato sin golpes y, justo después, el que ha sacado
    sube a la red. Solo con el silencio se confunde con el bote de antes de sacar."""
    t, z = hf.t.to_numpy(), hf.z.to_numpy()
    if r.get("second") is not None:
        k = np.flatnonzero((t >= r["second"] - 0.3) & (t <= r["second"] + 1.0))
        return int(k[np.argmax(z[k] >= 8)]) if len(k) else None
    k = np.flatnonzero((t >= r["start"] + 3) & (t <= min(r["end"], r["start"] + 16)) & (z >= 8))
    if not len(k):
        return None
    loud = t[z >= 8]
    silence = np.array([t[i] - max(loud[loud < t[i] - 0.4], default=r["start"]) for i in k]).clip(0, 3)
    return int(k[np.argmax(silence - 3 * np.nan_to_num(hf["a_S0b"].to_numpy()[k]))])


def noisy(hits: pd.DataFrame, seed: int, keep: float, loud: float) -> pd.DataFrame:
    """Los mismos golpes más otros sacados de otro rato, como si se oyera la pista de al lado: en muchas pistas no hay
    silencio entre puntos y con partidos tranquilos no se aprende. `orig` es el número del golpe de verdad (−1: añadido)."""
    h, rng = heard(hits), np.random.default_rng(seed)
    if not len(h):
        return h.assign(orig=np.zeros(0, int))
    end = h.t.max() + 1.0
    x = h[rng.random(len(h)) < keep]
    x = x.assign(t=(x.t + end * rng.uniform(0.1, 0.9)) % end, z=np.maximum(x.z * loud * rng.uniform(0.6, 1.2, len(x)), HIT_MIN_Z), orig=-1)
    return pd.concat([h.assign(orig=np.arange(len(h))), x]).sort_values("t", kind="stable").reset_index(drop=True)


@dataclass
class PointParams:
    bias: float = -0.067          # cuánto hay que creer que se juega (0 = P 0,5; más bajo = puntos más cortos)
    play: float = 1 / 3           # cuánto cuenta cada medio segundo de «se está jugando»: uno y el siguiente dicen casi lo
    # mismo, y contados enteros un rato de peloteo pesaba más que no haber visto ningún saque
    cost: float = 0.0             # lo que cuesta abrir un punto: más alto, menos puntos
    longest: float = 110.0        # s que puede durar un punto
    pre: float = 0.15             # el inicio, justo antes del golpe de saque
    post: float = 1.0             # el final, tras el último golpe
    min_gap: float = 3.0          # s que hay como poco entre dos saques: menos, es el mismo oído dos veces
    merge_offset: float = 0.15    # ver merge_repeated_serves
    max_fault_dur: float = 10.0   # ver merge_repeated_serves
    max_wait: float = 13.0        # ver merge_repeated_serves


def _logit(p: np.ndarray, eps: float) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def decode(t: np.ndarray, prob: np.ndarray, ht: np.ndarray, p_serve: np.ndarray, p: PointParams = PointParams()) -> list[tuple[int, int]]:
    """Reparto de puntos más probable: pares (golpe de saque, último golpe). Programación dinámica sobre los golpes."""
    n = len(ht)
    if not n:
        return []
    serve = _logit(p_serve, 0.01)
    play = np.r_[0, np.cumsum(_logit(prob, 0.02) * p.play + p.bias)]
    at = lambda x: play[np.searchsorted(t, x)]
    a, b = at(ht - 0.1), at(ht + p.post)
    best, back = np.zeros(n + 1), np.full(n + 1, -1)          # best[j]: lo mejor con los j primeros golpes
    for j in range(1, n + 1):
        lo = np.searchsorted(ht, ht[j - 1] - p.longest)
        v = best[lo:j] + serve[lo:j] - a[lo:j]
        k = int(np.argmax(v))
        best[j], value = best[j - 1], v[k] + b[j - 1] - p.cost
        if value > best[j]:
            best[j], back[j] = value, lo + k
    out, j = [], n
    while j > 0:
        if back[j] < 0:
            j -= 1
        else:
            out.append((int(back[j]), j - 1))
            j = back[j]
    return out[::-1]


class Certainty:
    """P(hay un punto que empieza y acaba más o menos aquí), sumando todos los repartos posibles y no solo el mejor:
    si hay otros casi igual de buenos (dos puntos en vez de uno, otro final…), baja.

    `play_t` y `serve_t` dicen cuánto se rebaja cada prueba (más alto, menos cuenta). Para saber de qué puntos dudar, lo
    de que se juega tiene que contar aún menos que al repartir, y el saque más: si no, un punto largo sale dudoso y uno
    sin saque claro, seguro. Con (2, 0.7) los mal puestos quedan bastante mejor separados (scripts/eval_points.py)."""

    def __init__(self, t: np.ndarray, prob: np.ndarray, ht: np.ndarray, p_serve: np.ndarray, p: PointParams = PointParams(),
                 play_t: float = 1.0, serve_t: float = 1.0):
        self.ht, self.p, n = ht, p, len(ht)
        play = np.r_[0, np.cumsum((_logit(prob, 0.02) * p.play + p.bias) / play_t)]
        at = lambda x: play[np.searchsorted(t, x)]
        self.open, self.close = (_logit(p_serve, 0.01) - p.cost) / serve_t - at(ht - 0.1), at(ht + p.post)
        self.hi = np.searchsorted(ht, ht + p.longest, side="right")
        lo = np.searchsorted(ht, ht - p.longest)
        self.before, self.after = np.zeros(n + 1), np.zeros(n + 1)     # log de la suma de los repartos hasta / desde aquí
        for j in range(1, n + 1):
            k = slice(lo[j - 1], j)
            self.before[j] = np.logaddexp(self.before[j - 1], np.logaddexp.reduce(self.before[k] + self.open[k]) + self.close[j - 1])
        for i in range(n - 1, -1, -1):
            v = self.after[i + 1:self.hi[i] + 1] + self.close[i:self.hi[i]]
            self.after[i] = np.logaddexp(self.after[i + 1], np.logaddexp.reduce(v) + self.open[i])

    def starts(self) -> np.ndarray:
        """P(un punto empieza en este golpe), para cada golpe."""
        n = len(self.ht)
        v = [self.before[i] + self.open[i] + np.logaddexp.reduce(self.close[i:self.hi[i]] + self.after[i + 1:self.hi[i] + 1]) for i in range(n)]
        return np.exp(np.minimum(np.array(v) - self.before[-1], 0.0)) if n else np.zeros(0)

    def __call__(self, start: float, end: float, near_start: float = 1.5, near_end: float = 3.0) -> float:
        total = -np.inf
        for i in np.flatnonzero(np.abs(self.ht - self.p.pre - start) <= near_start):
            j = np.arange(i, self.hi[i])
            j = j[np.abs(self.ht[j] + self.p.post - end) <= near_end]
            if len(j):
                total = np.logaddexp(total, self.before[i] + self.open[i] + np.logaddexp.reduce(self.close[j] + self.after[j + 1]))
        return float(np.exp(min(total - self.before[-1], 0.0)))


def glue(pairs: list[tuple[int, int]], ht: np.ndarray, p_serve: np.ndarray, min_gap: float) -> list[tuple[int, int]]:
    """Junta los puntos cuyo saque va pegado al del anterior (el golpe y su eco, o el bote de antes de sacar)."""
    out: list[tuple[int, int]] = []
    for i, j in pairs:
        if out and ht[i] - ht[out[-1][0]] < min_gap:
            k = out.pop()[0]
            i = i if p_serve[i] > p_serve[k] else k
        out.append((i, j))
    return out


def detect_points(t: np.ndarray, prob: np.ndarray, hf: pd.DataFrame, p_serve: np.ndarray, players: pd.DataFrame,
                  p: PointParams = PointParams()) -> list[dict]:
    ht = hf.t.to_numpy()
    pairs = glue(decode(t, prob, ht, p_serve, p), ht, p_serve, p.min_gap)
    # sin pisar el saque siguiente
    ends = [min(ht[j] + p.post, ht[k] - p.pre) for (_, j), (k, _) in zip(pairs, pairs[1:])] + [ht[j] + p.post for _, j in pairs[-1:]]
    out = merge_repeated_serves([(float(ht[i] - p.pre), float(e)) for (i, _), e in zip(pairs, ends)], players,
                                min_offset=p.merge_offset, max_fault_dur=p.max_fault_dur, max_wait=p.max_wait)
    serve = {float(ht[i] - p.pre): float(p_serve[i]) for i, _ in pairs}
    sure = Certainty(t, prob, ht, p_serve, p, play_t=2.0, serve_t=0.7)
    for d in out:
        d["p_serve"] = max(serve[d["start"]], serve[d["own_start"]])
        d["p_ok"] = sure(d["own_start"], d["end"])
    return out


def trim_edges(pts: list[dict], sure: float = 0.5, least: float = 0.02) -> list[dict]:
    """Quita el peloteo de antes del primer saque claro y lo que hay después del último (recoger la cámara). Ahí basta
    con que el saque se intuya: los de la pareja del fondo suelen salir poco claros, y si el partido (o el vídeo) acaba
    sacando ella, no se pueden tirar todos sus puntos. En el peloteo no se intuye ninguno."""
    ok = [i for i, p in enumerate(pts) if p["p_serve"] >= sure]
    return [p for i, p in enumerate(pts) if ok[0] <= i <= ok[-1] or p["p_serve"] >= least] if ok else pts


def missed(t: np.ndarray, prob: np.ndarray, pts: list[dict], ht: np.ndarray, p_serve: np.ndarray,
           least: float = 2.0, alone: float = 8.0, clear: float = 0.35, likely: float = 0.5, second: float = 10.5) -> list[dict]:
    """Ratos entre dos puntos en los que quizá falta otro. No se dan por puntos, se preguntan:
    - parece que se juega: suele ser que no se ha oído el saque. Si hay un punto a menos de `alone` s no se cuenta: es
      una falta de primer saque, o su final.
    - se ha visto un saque (con `p_serve`) y no se juega: una doble falta, o un punto de un solo golpe. También si no se
      ve tan claro pero, contando lo que se juega después, es más fácil que haya punto que no (`likely`), aunque no se
      sepa cuál de dos o tres golpes seguidos (el bote, el saque, el resto) lo empieza. Si se vuelve a sacar antes de
      `second` s era un primer saque fallado, y no falta nada."""
    out = []
    total = np.r_[0, np.cumsum(Certainty(t, prob, ht, p_serve, play_t=2 / 3).starts())]     # para preguntar basta con menos
    around = total[np.searchsorted(ht, ht + 0.65, side="right")] - total[np.searchsorted(ht, ht - 0.65)]
    serves = (p_serve >= clear) | (around >= likely)
    for a, b in zip(pts, pts[1:]):
        lone = ht[serves & (ht > a["end"] + 3.0) & (ht < b["start"] - second)]
        for k, s in enumerate(lone):
            if k == 0 or s - lone[k - 1] > second:
                out.append({"start": float(s - 0.15), "end": float(s + 4.0), "p_serve": float(p_serve[ht == s].max())})
        on = np.r_[False, (prob >= 0.5) & (t > a["end"]) & (t < b["start"]), False]
        for i, j in np.flatnonzero(np.diff(on.astype(int))).reshape(-1, 2):
            if (j - i) * (t[1] - t[0]) >= least and t[i] - a["end"] >= alone and b["start"] - t[j - 1] >= alone:
                q = {"start": float(t[i] - 2.0), "end": float(t[j - 1] + 2.5)}
                if not any(q["start"] < o["end"] and o["start"] < q["end"] for o in out):
                    out.append(q)
    return sorted(out, key=lambda q: q["start"])
