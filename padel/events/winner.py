"""Propuesta de quién gana cada punto, aprendida de los puntos que ya ha respondido el usuario.

Por cada punto se sigue la bola (candidatas del detector de bola guardadas en data/<id>/ball/points/) y se
sacan pistas relativas al lado de la cámara: quién golpeó por última vez (bola pegada a un jugador al
sonar el golpe, con los golpes alternando de lado desde el saque), dónde está la bola al final, botes,
cuánto se ve, duración… Un modelo sencillo aprende de todos los puntos respondidos (de todos los
partidos) la probabilidad de que gane el lado cercano. El decodificador del marcador la combina con el
saque y el resultado, y la pestaña «¿Quién ganó?» la propone para que solo haya que confirmar.

Con vídeos a 30 fps acierta ~2 de cada 3; con más partidos respondidos y vídeos a 50 fps debería mejorar.
"""

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from padel.config import MatchDir

AUDIO_LAG = 0.08         # el sonido llega ~2–3 fotogramas después de verse el golpe
TN, TF = 0.2, 0.06       # bola «pegada» a un jugador cercano / lejano (distancia a su caja / alto de la caja)
NET_Y_DEFAULT = 342.0
MIN_TRAIN = 30           # puntos respondidos necesarios para proponer algo


def _points_dir(md: MatchDir) -> Path:
    d = md / "ball" / "points"
    d.mkdir(parents=True, exist_ok=True)
    return d


def track_points(md: MatchDir, points: list[dict], log=print) -> int:
    """Candidatas de bola de cada punto (lo ya hecho no se repite). `points`: [{key, start, end}]."""
    from padel.perception.ball import load_model
    from padel.perception.ball_track import detect_window

    d = _points_dir(md)
    todo = [p for p in points if not (d / f"{p['key']}.npz").exists()]
    model = load_model() if todo else None
    for n, p in enumerate(todo):
        t, cands = detect_window(md, p["start"] - 0.7, p["end"] + 2.0, model)
        rows = [(i, x, y, s) for i, c in enumerate(cands) for x, y, s in c]
        np.savez_compressed(d / f"{p['key']}.npz", t=t, c=np.array(rows, np.float32).reshape(-1, 4))
        if n % 10 == 0:
            log(f"bola: {n}/{len(todo)} puntos")
    return len(todo)


def load_cands(md: MatchDir, key: str):
    f = md / "ball" / "points" / f"{key}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    cands = [[] for _ in range(len(z["t"]))]
    for i, x, y, s in z["c"]:
        cands[int(i)].append((float(x), float(y), float(s)))
    return z["t"], cands


# ── pistas de un punto ──────────────────────────────────────────────
class _Ctx:
    def __init__(self, md: MatchDir):
        import json

        self.players = pd.read_parquet(md / "players.parquet")
        self.players = self.players[(self.players.conf > 0.3) & self.players.cx.between(-1.5, 11.5)
                                    & self.players.cy.between(-4, 24)]
        self.hits = pd.read_parquet(md / "audio_hits.parquet").t.to_numpy()
        court = json.loads((md / "court.json").read_text())
        self.Hm = np.array(court["H_img_to_court"])
        Hi = np.linalg.inv(self.Hm)
        self.net_y = float(cv2.perspectiveTransform(np.float32([[[5, 10]]]), Hi)[0, 0, 1]) if Hi is not None else NET_Y_DEFAULT

    def to_court(self, xy: np.ndarray) -> np.ndarray:
        return cv2.perspectiveTransform(np.float32(xy)[None], self.Hm)[0]

    def boxes_at(self, t: float) -> pd.DataFrame:
        w = self.players[(self.players.t >= t - 0.1) & (self.players.t <= t + 0.1)]
        if not len(w):
            return w
        return w[w.t == w.t.iloc[np.abs(w.t.to_numpy() - t).argmin()]]


def _ball_at(tr, t: float, k: int = 1):
    i = int(np.searchsorted(tr.t, t))
    best = None
    for j in range(max(0, i - k), min(len(tr.t), i + k + 1)):
        if tr.state[j] == "vista" and (best is None or abs(tr.t[j] - t) < abs(tr.t[best] - t)):
            best = j
    return None if best is None else tr.xy[best]


def _hit(ctx: _Ctx, tr, t: float) -> dict:
    """Distancia (relativa al alto de la caja) de la bola al jugador más cercano de cada lado al sonar el golpe."""
    b = _ball_at(tr, t - AUDIO_LAG)
    out = {"t": t, "dn": 9.0, "df": 9.0}
    if b is None:
        return out
    for _, p in ctx.boxes_at(t - AUDIO_LAG).iterrows():
        dx = max(p.x1 - b[0], 0, b[0] - p.x2)
        dy = max(p.y1 - b[1], 0, b[1] - p.y2)
        k = "dn" if p.cy <= 10 else "df"
        out[k] = min(out[k], math.hypot(dx, dy) / max(p.y2 - p.y1, 1))
    return out


def _last_hitter_viterbi(fs: list[dict], serve_near: bool, scale: float = 0.1, c_none: float = 0.05) -> float:
    """P(el último golpe de pala es del lado cercano): cada sonido es golpe del lado que toca (alternando
    desde el saque) o no es de pala (bote, cristal, red)."""
    if not fs:
        return 1.0 if serve_near else 0.0

    def emit(f, side):
        if f["dn"] >= 9 and f["df"] >= 9:
            return 0.5
        if side is None:
            return c_none
        return math.exp(-(f["dn"] if side else f["df"]) / scale) + 0.02
    V = {serve_near: 0.0}
    for f in fs:
        nv = {}
        for nxt, lp in V.items():
            for key, val in ((nxt, lp + math.log(emit(f, None))), (not nxt, lp + math.log(emit(f, nxt)))):
                nv[key] = max(nv.get(key, -1e18), val)
        V = nv
    m = max(V.values())
    tot = sum(math.exp(v - m) for v in V.values())
    return math.exp(V.get(False, -1e18) - m) / tot      # se espera al lejano → el último fue el cercano


def _kinks(tr, ang: float = 35.0, k: int = 2) -> list[tuple]:
    seen = np.array([s == "vista" for s in tr.state])
    out = []
    for i in range(k, len(tr.t) - k):
        if not (seen[i] and seen[i - k] and seen[i + k]):
            continue
        vin, vout = (tr.xy[i] - tr.xy[i - k]) / k, (tr.xy[i + k] - tr.xy[i]) / k
        ni, no = np.linalg.norm(vin), np.linalg.norm(vout)
        if ni < 1 or no < 1:
            continue
        a = math.degrees(math.acos(float(np.clip(np.dot(vin, vout) / ni / no, -1, 1))))
        if a > ang:
            if out and i - out[-1][0] <= 2:
                if a > out[-1][1]:
                    out[-1] = (i, a, vin, vout)
            else:
                out.append((i, a, vin, vout))
    return [(i, tr.t[i], tr.xy[i], vin, vout) for i, a, vin, vout in out]


def features(ctx: _Ctx, t: np.ndarray, cands: list, start: float, end: float, t_serve: float,
             serve_near: bool) -> dict:
    from padel.perception.ball_track import _server_box, feet_at, follow

    tr = follow(t, cands, t_serve, _server_box(ctx.players, t_serve, serve_near), feet_at(ctx.players, t))
    seen = np.array([s == "vista" for s in tr.state])
    fs = [_hit(ctx, tr, h) for h in ctx.hits[(ctx.hits >= t_serve - 0.05) & (ctx.hits <= end + 0.3)]]
    pad = [f for f in fs if f["dn"] < TN or f["df"] < TF]
    f = {"serve_near": 1.0 if serve_near else -1.0}
    if pad:
        lp = pad[-1]
        f["lh"] = 1.0 if (lp["dn"] / TN) < (lp["df"] / TF) else -1.0
        f["lh_dt"] = end - lp["t"]
    else:
        f["lh"], f["lh_dt"] = 0.0, 5.0
    f["n_pad_par"] = (1.0 if len(pad) % 2 else -1.0) * f["serve_near"]
    f["n_hits"] = float(len(fs))
    f["vit"] = 2 * _last_hitter_viterbi(fs, serve_near) - 1
    for w in (0.5, 1.0, 2.0):
        win = (tr.t >= end - w) & (tr.t <= end + 0.3)
        ys = tr.xy[seen & win, 1]
        f[f"near_frac_{w}"] = float((ys > ctx.net_y).mean()) if len(ys) else 0.5
        f[f"ymean_{w}"] = float(ys.mean() - ctx.net_y) / 100 if len(ys) else 0.0
        f[f"seen_{w}"] = float((seen & win).sum()) / max(1, win.sum())
    idx = np.flatnonzero(seen & (tr.t <= end + 0.3))
    f["last_y"] = (tr.xy[idx[-1], 1] - ctx.net_y) / 100 if len(idx) else 0.0
    f["last_dt"] = end - tr.t[idx[-1]] if len(idx) else 5.0
    ks = [k for k in _kinks(tr) if end - 1.5 <= k[1] <= end + 0.3 and k[3][1] > 0 and k[4][1] < 0]
    b = [y for y in (ctx.to_court(np.array([k[2]]))[0, 1] for k in ks) if -2 < y < 22]
    f["bounce_near"] = (np.mean([y < 10 for y in b]) * 2 - 1) if b else 0.0
    f["n_bounce"] = float(len(b))
    f["dur"] = end - t_serve
    return f


def feature_table(md: MatchDir, points: list[dict]) -> pd.DataFrame:
    """Pistas de los puntos con la bola ya seguida (`points` de score_match: key, start, end, t_serve,
    serve_near). Se guardan en data/<id>/winner_feats.parquet y solo se calculan las que faltan."""
    p = md / "winner_feats.parquet"
    old = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    have = set(old.index) if len(old) else set()
    ctx, rows = None, {}
    for q in points:
        if q["key"] in have:
            continue
        c = load_cands(md, q["key"])
        if c is None:
            continue
        ctx = ctx or _Ctx(md)
        rows[q["key"]] = features(ctx, *c, q["start"], q["end"], q["t_serve"], q["serve_near"])
    if rows:
        old = pd.concat([old, pd.DataFrame.from_dict(rows, orient="index")])
        old.to_parquet(p)
    return old


# ── modelo ──────────────────────────────────────────────────────────
def save_training(md: MatchDir, feats: pd.DataFrame, near_won: dict[str, bool]) -> None:
    """Puntos respondidos de este partido, con sus pistas y si ganó el lado cercano (para entrenar).
    Cada fila se llama «<partido>/<punto>»."""
    keys = [k for k in near_won if k in feats.index]
    df = feats.loc[keys].copy()
    df["near_won"] = [near_won[k] for k in keys]
    df.index = [f"{md.id}/{k}" for k in keys]
    df.to_parquet(md / "winner_train.parquet")


def _training_set() -> pd.DataFrame:
    parts = [pd.read_parquet(m / "winner_train.parquet") for m in MatchDir.all() if (m / "winner_train.parquet").exists()]
    return pd.concat(parts) if parts else pd.DataFrame()


def predict(md: MatchDir, feats: pd.DataFrame) -> dict[str, float]:
    """P(gana el lado cercano) de cada punto, con un modelo entrenado con todo lo respondido. Para los
    puntos ya respondidos se usa un modelo que no los ha visto (validación cruzada), así la confianza que
    se muestra es honesta. Vacío si aún hay pocos puntos respondidos."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_predict

    train = _training_set()
    if len(train) < MIN_TRAIN or train.near_won.nunique() < 2 or not len(feats):
        return {}
    cols = [c for c in train.columns if c != "near_won" and c in feats.columns]
    X, y = train[cols].fillna(0).to_numpy(), train.near_won.astype(int).to_numpy()
    mdl = RandomForestClassifier(300, min_samples_leaf=3, random_state=0).fit(X, y)
    p = dict(zip(feats.index, mdl.predict_proba(feats[cols].fillna(0).to_numpy())[:, 1]))
    seen = [k for k in feats.index if f"{md.id}/{k}" in train.index]
    if seen:
        cv = cross_val_predict(RandomForestClassifier(300, min_samples_leaf=3, random_state=0), X, y,
                               cv=min(5, int(y.sum()), int(len(y) - y.sum())), method="predict_proba")[:, 1]
        cvp = dict(zip(train.index, cv))
        p.update({k: cvp[f"{md.id}/{k}"] for k in seen})
    return {k: float(v) for k, v in p.items()}
