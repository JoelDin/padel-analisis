"""Entrenamiento y predicción de la detección de puntos con todos los vídeos etiquetados.

Se entrenan dos clasificadores (en juego cada 0,5 s y golpe de saque) con los tramos etiquetados de
todos los partidos. Si el vídeo a analizar también tiene etiquetas, su parte etiquetada se predice
con validación cruzada por mitades (nunca con un modelo que haya visto esas mismas etiquetas).
"""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from padel.config import MatchDir
from padel.events.features import audio_features, grid, labels_on_grid, player_features, player_frames
from padel.events.points import PointParams, detect_points, hit_features, serve_targets


@dataclass
class MatchData:
    md: MatchDir
    t: np.ndarray
    X: pd.DataFrame
    hits: pd.DataFrame
    hf: pd.DataFrame
    players: pd.DataFrame
    labeled: tuple[float, float] | None    # tramo etiquetado (s)
    y: np.ndarray | None = None
    ys: np.ndarray | None = None


def load(md: MatchDir) -> MatchData:
    meta = json.loads((md / "meta.json").read_text())
    hits = pd.read_parquet(md / "audio_hits.parquet")
    players = pd.read_parquet(md / "players.parquet")
    t1 = min(meta["duration"], float(players.t.max()))
    t = grid(t1)
    X = pd.concat([audio_features(t, hits), player_features(t, player_frames(players))], axis=1)
    hf = hit_features(hits, players)
    hf = hf[hf.t < t1].reset_index(drop=True)
    d = MatchData(md, t, X, hits, hf, players, None)
    if (md / "labels.json").exists():
        m = md.match
        R = [r for r in json.loads((md / "labels.json").read_text())["rallies"] if r["start"] >= m.start_time]
        if R:
            d.labeled = (m.start_time - 2.0, max(r["end"] for r in R) + 5.0)
            d.y = labels_on_grid(t, [(r["start"], r["end"]) for r in R])
            d.ys = serve_targets(R, hf)
    return d


def _instant_clf():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15)


def _serve_clf():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=10)


def _fit(train: list[tuple[MatchData, np.ndarray, np.ndarray]]):
    """train: (datos, máscara de instantes, máscara de golpes) de cada partido."""
    X = pd.concat([d.X[mi] for d, mi, _ in train])
    y = np.concatenate([d.y[mi] for d, mi, _ in train])
    H = pd.concat([d.hf.drop(columns="t")[mh] for d, _, mh in train])
    ys = np.concatenate([d.ys[mh] for d, _, mh in train])
    return _instant_clf().fit(X, y), _serve_clf().fit(H, ys)


def _in(x: np.ndarray, rng: tuple[float, float]) -> np.ndarray:
    return (x >= rng[0]) & (x < rng[1])


def predict(target: MatchData, others: list[MatchData]) -> tuple[np.ndarray, np.ndarray]:
    """P(en juego) por instante y P(saque) por golpe para `target`."""
    base = [(d, _in(d.t, d.labeled), _in(d.hf.t.to_numpy(), d.labeled)) for d in others if d.labeled]
    prob, p_serve = np.zeros(len(target.t)), np.zeros(len(target.hf))
    ht = target.hf.t.to_numpy()
    if target.labeled:
        a, b = target.labeled
        mid = (a + b) / 2
        halves = [(a, mid), (mid, b)]
        for k, test in enumerate(halves):
            tr = halves[1 - k]
            ci, cs = _fit(base + [(target, _in(target.t, tr), _in(ht, tr))])
            mi, mh = _in(target.t, test), _in(ht, test)
            prob[mi] = ci.predict_proba(target.X[mi])[:, 1]
            p_serve[mh] = cs.predict_proba(target.hf.drop(columns="t")[mh])[:, 1]
        rest_i, rest_h = ~_in(target.t, target.labeled), ~_in(ht, target.labeled)
        base = base + [(target, _in(target.t, target.labeled), _in(ht, target.labeled))]
    else:
        rest_i, rest_h = np.ones(len(target.t), bool), np.ones(len(ht), bool)
    if rest_i.any() and base:
        ci, cs = _fit(base)
        prob[rest_i] = ci.predict_proba(target.X[rest_i])[:, 1]
        if rest_h.any():
            p_serve[rest_h] = cs.predict_proba(target.hf.drop(columns="t")[rest_h])[:, 1]
    return prob, p_serve


def detect(video_id: str, params: PointParams = PointParams()) -> list[dict]:
    target = load(MatchDir(video_id))
    others = [load(md) for md in MatchDir.all() if md.id != video_id and (md / "labels.json").exists()
              and (md / "players.parquet").exists()]
    prob, p_serve = predict(target, others)
    pts = detect_points(target.t, prob, target.hits, target.hf, p_serve, target.players, params)
    m = target.md.match
    pts = [p for p in pts if p["start"] >= m.start_time - 1.0 and m.counts(p["start"] + 0.15)]
    # antes del primer saque claro y después del último: colocar/recoger la cámara, peloteo (si el usuario
    # ya dijo cuándo empieza y acaba cada set, eso manda: con una cámara nueva puede no haber saques claros)
    sure = [i for i, p in enumerate(pts) if p["p_serve"] >= 0.5]
    if sure and not m.set_times:
        pts = [p for i, p in enumerate(pts) if sure[0] <= i <= sure[-1] or p["p_serve"] >= 0.2]
    # un punto metido dentro de otro (saque repetido unido hacia atrás): se quedan como uno solo
    out: list[dict] = []
    for p in pts:
        if out and p["start"] < out[-1]["end"]:
            q = out[-1]
            out[-1] = {**q, "end": max(q["end"], p["end"]), "p_serve": max(q["p_serve"], p["p_serve"])}
        else:
            out.append(p)
    return out
