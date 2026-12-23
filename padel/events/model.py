"""Entrenamiento y predicción de la detección de puntos con todos los vídeos etiquetados.

Se entrenan tres modelos (en juego cada 0,5 s, golpe de saque y dónde acaba el punto) con los tramos
etiquetados de todos los partidos. Si el vídeo a analizar también tiene etiquetas, su parte etiquetada se
predice con validación cruzada por mitades (nunca con un modelo que haya visto esas mismas etiquetas).

Si en data/ no hay ningún partido etiquetado (instalación nueva, o se ha quitado) se usa el entrenamiento que
viene con el programa (entrenamiento.npz, hecho con scripts/exportar_entrenamiento.py).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from padel.config import MatchDir
from padel.events import ends
from padel.events.features import audio_features, grid, labels_on_grid, player_features, player_frames
from padel.events.points import PointParams, detect_points, hit_features, serve_targets
from padel.perception.tables import read_hits, read_players

BUNDLED = Path(__file__).with_name("entrenamiento.npz")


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
    pf: pd.DataFrame | None = None
    rallies: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class Train:
    """Ejemplos de un partido (o de media parte) para entrenar los tres modelos."""
    X: pd.DataFrame
    y: np.ndarray
    H: pd.DataFrame
    ys: np.ndarray
    rng: tuple[float, float] = (0.0, 0.0)
    data: MatchData | None = None          # de dónde sale (los del fichero ya traen los del final hechos)
    end_rows: ends.Rows | None = None


@dataclass
class Models:
    instant: HistGradientBoostingClassifier
    serve: HistGradientBoostingClassifier
    end: ends.EndModel


def load(md: MatchDir) -> MatchData:
    meta = json.loads((md / "meta.json").read_text())
    hits, players = read_hits(md / "audio_hits.parquet"), read_players(md / "players.parquet")
    if not len(hits):
        raise ValueError("no se oye ningún golpe en el vídeo: sin sonido no se pueden encontrar los puntos")
    if not len(players):
        raise ValueError("no se ha visto a ningún jugador en el vídeo: revisa la pista y vuelve a detectarlos")
    t1 = min(meta["duration"], float(players.t.max()))
    t = grid(t1)
    pf = player_frames(players)
    X = pd.concat([audio_features(t, hits), player_features(t, pf)], axis=1)
    hf = hit_features(hits, players, pf)
    hf = hf[hf.t < t1].reset_index(drop=True)
    d = MatchData(md, t, X, hits, hf, players, None, pf=pf)
    if (md / "labels.json").exists():
        m = md.match
        R = [r for r in json.loads((md / "labels.json").read_text())["rallies"] if r["start"] >= m.start_time]
        if R:
            d.labeled = (m.start_time - 2.0, max(r["end"] for r in R) + 5.0)
            d.rallies = [(r["start"], r["end"]) for r in R]
            d.y = labels_on_grid(t, d.rallies)
            d.ys = serve_targets(R, hf)
    return d


def _instant_clf():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15)


def _serve_clf():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=10)


def _in(x: np.ndarray, rng: tuple[float, float]) -> np.ndarray:
    return (x >= rng[0]) & (x < rng[1])


def _examples(d: MatchData, rng: tuple[float, float]) -> Train:
    mi, mh = _in(d.t, rng), _in(d.hf.t.to_numpy(), rng)
    return Train(d.X[mi], d.y[mi], d.hf.drop(columns="t")[mh], d.ys[mh], rng, d)


def _fit_instant(train: list[Train]) -> HistGradientBoostingClassifier:
    return _instant_clf().fit(pd.concat([t.X for t in train]), np.concatenate([t.y for t in train]))


def end_rows(train: list[Train], blocks: int = 3) -> list[ends.Rows]:
    """Ejemplos de finales. Usan P(en juego), que para estos mismos puntos se calcula sin haberlos visto (por
    bloques): si no, saldría demasiado buena y el modelo se fiaría de ella más de la cuenta."""
    out = [t.end_rows for t in train if t.end_rows is not None]
    for i, tr in enumerate(train):
        if tr.end_rows is not None:
            continue
        d, prob = tr.data, np.zeros(len(tr.data.t))
        edges = np.linspace(*tr.rng, blocks + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            rest = [_examples(d, r) for r in ((tr.rng[0], a), (b, tr.rng[1])) if r[1] > r[0]]
            rest = [r for r in [*train[:i], *rest, *train[i + 1:]] if len(r.y)]
            m = _in(d.t, (a, b))
            if m.any() and len(np.unique(np.concatenate([r.y for r in rest]))) == 2:
                prob[m] = _fit_instant(rest).predict_proba(d.X[m])[:, 1]
        t, X = ends.features(d.hits, d.pf, d.t, prob)
        out.append(ends.training_rows(t, X, d.rallies, tr.rng))
    return out


def fit(train: list[Train]) -> Models:
    serve = _serve_clf().fit(pd.concat([t.H for t in train]), np.concatenate([t.ys for t in train]))
    return Models(_fit_instant(train), serve, ends.EndModel(end_rows(train)))


def save_bundled(path: Path = BUNDLED) -> int:
    """Guarda los ejemplos de todos los partidos etiquetados para que el programa funcione sin ellos."""
    train = [_examples(d, d.labeled) for d in map(load, _labelled()) if d.labeled]
    if not train:
        raise ValueError("no hay ningún partido etiquetado")
    rows = end_rows(train)
    tables = {"X": pd.concat([t.X for t in train]), "H": pd.concat([t.H for t in train]),
              "E": pd.concat([r.X for r in rows]), "L": pd.concat([r.X_last for r in rows])}
    arrays = {k: v.to_numpy(np.float64) for k, v in tables.items()}
    arrays |= {f"{k}_cols": np.array(v.columns, dtype=str) for k, v in tables.items()}
    arrays |= {"y": np.concatenate([t.y for t in train]), "ys": np.concatenate([t.ys for t in train]),
               "e": np.concatenate([r.y for r in rows]), "tail": np.concatenate([r.tail for r in rows])}
    np.savez_compressed(path, **arrays)
    return len(arrays["tail"])


def load_bundled(path: Path = BUNDLED) -> list[Train]:
    if not path.exists():
        return []
    with np.load(path) as z:
        X, H, E, L = (pd.DataFrame(z[k], columns=z[f"{k}_cols"]) for k in "XHEL")
        return [Train(X, z["y"], H, z["ys"], end_rows=ends.Rows(E, z["e"], L, z["tail"]))]


def _labelled(but: str | None = None) -> list[MatchDir]:
    return [md for md in MatchDir.all() if md.id != but and (md / "labels.json").exists()
            and (md / "players.parquet").exists() and (md / "audio_hits.parquet").exists()]


@dataclass
class Prediction:
    prob: np.ndarray                                        # P(en juego) por instante
    p_serve: np.ndarray                                     # P(saque) por golpe de hf
    ends: list[tuple[tuple[float, float], ends.EndModel]]   # (tramo, modelo de finales que no lo ha visto)


def predict_all(target: MatchData, base: list[Train]) -> Prediction:
    prob, p_serve, models = np.zeros(len(target.t)), np.zeros(len(target.hf)), []
    ht = target.hf.t.to_numpy()
    H = target.hf.drop(columns="t")

    def apply(m: Models, mi: np.ndarray, mh: np.ndarray, spans) -> None:
        if mi.any():
            prob[mi] = m.instant.predict_proba(target.X[mi])[:, 1]
        if mh.any():
            p_serve[mh] = m.serve.predict_proba(H[mh])[:, 1]
        models.extend((s, m.end) for s in spans)
    inf = float("inf")
    if not target.labeled:
        if base:
            apply(fit(base), np.ones(len(prob), bool), np.ones(len(ht), bool), [(-inf, inf)])
        return Prediction(prob, p_serve, models)
    a, b = target.labeled
    mid = (a + b) / 2
    for test, tr in (((a, mid), (mid, b)), ((mid, b), (a, mid))):
        train = [t for t in [*base, _examples(target, tr)] if len(t.y)]
        if train and len(np.unique(np.concatenate([t.y for t in train]))) == 2 \
                and len(np.unique(np.concatenate([t.ys for t in train]))) == 2:
            apply(fit(train), _in(target.t, test), _in(ht, test), [test])
    rest_i, rest_h = ~_in(target.t, target.labeled), ~_in(ht, target.labeled)
    if rest_i.any() or rest_h.any():
        apply(fit([*base, _examples(target, target.labeled)]), rest_i, rest_h, [(-inf, a), (b, inf)])
    return Prediction(prob, p_serve, models)


def predict(target: MatchData, others: list[MatchData]) -> tuple[np.ndarray, np.ndarray]:
    """P(en juego) por instante y P(saque) por golpe para `target`."""
    p = predict_all(target, [_examples(d, d.labeled) for d in others if d.labeled])
    return p.prob, p.p_serve


def fix_ends(target: MatchData, pred: Prediction, pts: list[dict]) -> list[dict]:
    """Los puntos con el final corregido por el modelo de finales que toca a cada tramo."""
    t, X = ends.features(target.hits, target.pf, target.t, pred.prob)
    out = []
    for (a, b), m in sorted(pred.ends, key=lambda e: e[0]):
        out += m.adjust([p for p in pts if a <= p["start"] < b], t, X)
    return sorted(out, key=lambda p: p["start"])


def detect(video_id: str, params: PointParams = PointParams()) -> list[dict]:
    target = load(MatchDir(video_id))
    base = []
    for md in _labelled(but=video_id):
        try:
            d = load(md)
        except (ValueError, OSError, KeyError):      # otro partido con ficheros dañados no puede parar este
            continue
        if d.labeled:
            base.append(_examples(d, d.labeled))
    if not base and not target.labeled:
        base = load_bundled()
        if not base:
            raise RuntimeError("no hay ningún partido etiquetado del que aprender a encontrar los puntos")
    pred = predict_all(target, base)
    pts = detect_points(target.t, pred.prob, target.hits, target.hf, pred.p_serve, target.players, params)
    pts = fix_ends(target, pred, pts)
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
