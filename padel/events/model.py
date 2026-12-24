"""Entrenamiento y predicción de la detección de puntos.

Se entrenan tres modelos (en juego cada 0,5 s, golpe de saque y dónde acaba el punto) con todo lo que se sabe: los
ejemplos que vienen con el programa (entrenamiento.npz, hecho con scripts/exportar_entrenamiento.py), los partidos
etiquetados de data/ y lo que el usuario ha contestado al revisar puntos dudosos, también en el propio partido. Así,
cuanto más se corrige, mejor sale lo siguiente que se graba en la misma pista.

Cada partido se usa también con golpes de más mezclados (`points.noisy`), como si se oyera la pista de al lado.

Si el vídeo a analizar está etiquetado entero, su parte etiquetada se predice con validación cruzada por mitades
(nunca con un modelo que haya visto esas mismas etiquetas), para que lo que sale sirva para medir.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from padel.config import MatchDir
from padel.events import ends, labels
from padel.events.features import grid, grid_features, labels_on_grid, player_frames
from padel.events.labels import Labels
from padel.events.points import PointParams, detect_points, heard, hit_features, missed, noisy, serve_targets
from padel.perception.tables import read_hits, read_players

BUNDLED = Path(__file__).with_name("entrenamiento.npz")
NOISE = ((0.35, 0.8), (0.7, 0.8), (1.0, 1.0))       # (parte de los golpes que se repiten fuera de sitio, volumen)
SEEDS = 4                                            # modelos que se promedian


@dataclass
class MatchData:
    md: MatchDir
    t: np.ndarray
    X: pd.DataFrame
    hits: pd.DataFrame
    hf: pd.DataFrame
    players: pd.DataFrame
    pf: pd.DataFrame
    labels: list[Labels] = field(default_factory=list)

    @property
    def full(self) -> Labels | None:
        """Las etiquetas del partido entero, si las tiene."""
        return next((x for x in self.labels if x.kind == "puntos"), None)


@dataclass
class Train:
    """Ejemplos de un partido (o de un trozo) para entrenar los tres modelos."""
    X: pd.DataFrame
    y: np.ndarray
    H: pd.DataFrame
    ys: np.ndarray
    key: str = ""                          # de qué partido y de qué etiquetas sale (sin decir cuál es)
    digest: str = ""                       # para saber si esas etiquetas han cambiado
    end_rows: ends.Rows | None = None
    data: MatchData | None = None          # de dónde sale (los del fichero ya traen los del final hechos)
    labels: Labels | None = None
    rng: tuple[float, float] = (-np.inf, np.inf)


@dataclass
class Models:
    instant: list[HistGradientBoostingClassifier]
    serve: list[HistGradientBoostingClassifier]
    end: ends.EndModel


def key(video_id: str, kind: str) -> str:
    return hashlib.sha1(f"{video_id}/{kind}".encode()).hexdigest()[:12]


def load(md: MatchDir) -> MatchData:
    meta = json.loads((md / "meta.json").read_text())
    hits, players = read_hits(md / "audio_hits.parquet"), read_players(md / "players.parquet")
    if not len(hits):
        raise ValueError("no se oye ningún golpe en el vídeo: sin sonido no se pueden encontrar los puntos")
    if not len(players):
        raise ValueError("no se ha visto a ningún jugador en el vídeo: revisa la pista y vuelve a detectarlos")
    t1 = min(meta["duration"], float(players.t.max()))
    hits = heard(hits)
    hits = hits[hits.t < t1].reset_index(drop=True)
    t, pf = grid(t1), player_frames(players)
    d = MatchData(md, t, grid_features(t, hits, pf), hits, hit_features(hits, players, pf), players, pf)
    d.labels = labels.of(md)
    return d


def _clf(leaves: int, rounds: int, seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=rounds, learning_rate=0.05, max_leaf_nodes=leaves, min_samples_leaf=15,
                                          l2_regularization=1.0, max_features=0.4, random_state=seed)


def _in(x: np.ndarray, rng: tuple[float, float]) -> np.ndarray:
    return (x >= rng[0]) & (x < rng[1])


def examples(d: MatchData, lab: Labels, rng: tuple[float, float] = (-np.inf, np.inf), noise: bool = True) -> Train:
    """Lo etiquetado entre los segundos `rng`, tal cual y con ruido de otras pistas."""
    ht = d.hf.t.to_numpy()
    y, ys = labels_on_grid(d.t, [(r["start"], r["end"]) for r in lab.rallies]), serve_targets(lab.sure_starts(), d.hf)
    mt = lab.known(d.t) & _in(d.t, rng)
    X, Y, H, YS = [], [], [], []
    for seed, (keep, loud) in enumerate(((0.0, 1.0), *(NOISE if noise else ()))):
        if keep:
            h = noisy(d.hits, seed, keep, loud)
            orig = h.orig.to_numpy()
            x, hf = grid_features(d.t, h, d.pf), hit_features(h, d.players, d.pf)
            s = np.where(orig >= 0, ys[orig], False)
        else:
            x, hf, s = d.X, d.hf, ys
        t = hf.t.to_numpy()
        mh = lab.known(t) & _in(t, rng)
        X.append(x[mt]); Y.append(y[mt]); H.append(hf.drop(columns="t")[mh]); YS.append(s[mh])   # noqa: E702
    return Train(pd.concat(X), np.concatenate(Y), pd.concat(H), np.concatenate(YS), key(d.md.id, lab.kind), lab.digest(),
                 data=d, labels=lab, rng=rng)


def _learnable(train: list[Train]) -> bool:
    return bool(train) and all(len(np.unique(np.concatenate([getattr(t, c) for t in train]))) == 2 for c in ("y", "ys"))


def _fit_instant(train: list[Train], seeds: int = SEEDS) -> list[HistGradientBoostingClassifier]:
    X, y = pd.concat([t.X for t in train]), np.concatenate([t.y for t in train])
    return [_clf(12, 250, s).fit(X, y) for s in range(seeds)]


def _mean(models: list, X: pd.DataFrame) -> np.ndarray:
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0) if len(X) else np.zeros(0)


def end_rows(train: list[Train], blocks: int = 3) -> list[ends.Rows]:
    """Ejemplos de finales. Usan P(en juego), que para estos mismos puntos se calcula sin haberlos visto (con los demás
    partidos o, si no hay, por bloques): si no, saldría demasiado buena y el modelo se fiaría de ella de más."""
    out = [t.end_rows for t in train if t.end_rows is not None]
    for tr in train:
        if tr.end_rows is not None:
            continue
        d, prob = tr.data, np.zeros(len(tr.data.t))
        rest = [t for t in train if t.key != tr.key and (t.data is None or t.data.md.id != d.md.id)]
        if _learnable(rest):
            prob = _mean(_fit_instant(rest, 1), d.X)
        else:
            m = tr.labels.known(d.t) & _in(d.t, tr.rng)
            edges = np.linspace(d.t[m].min(), d.t[m].max() + 1, blocks + 1) if m.any() else []
            for a, b in zip(edges[:-1], edges[1:]):
                part = [examples(d, tr.labels, r, noise=False) for r in ((tr.rng[0], a), (b, tr.rng[1])) if r[1] > r[0]]
                if _learnable(part):
                    i = _in(d.t, (a, b))
                    prob[i] = _mean(_fit_instant(part, 1), d.X[i])
        t, X = ends.features(d.hits, d.pf, d.t, prob)
        # aquí sí valen los golpes junto a un final sin confirmar: esos puntos ya se saltan enteros
        inside = np.any([(t >= a) & (t <= b) for a, b in tr.labels.spans], axis=0) & _in(t, tr.rng)
        out.append(ends.training_rows(t, X, tr.labels.rallies, inside))
    return out


def fit(train: list[Train]) -> Models:
    H, ys = pd.concat([t.H for t in train]), np.concatenate([t.ys for t in train])
    return Models(_fit_instant(train), [_clf(8, 200, s).fit(H, ys) for s in range(SEEDS)], ends.EndModel(end_rows(train)))


# ── ejemplos que vienen con el programa ─────────────────────────────
def save_bundled(path: Path = BUNDLED, extra: list[tuple[str, Labels]] = ()) -> int:
    """Guarda los ejemplos de todos los partidos etiquetados para que el programa funcione sin ellos. `extra`:
    etiquetas que no están en data/ (id del partido, etiquetas). Solo lleva números, ni nombres ni fechas."""
    data = {md.id: load(md) for md in _labelled(also={i for i, _ in extra})}
    for i, lab in extra:
        lab.kind = "extra"
        data[i].labels.append(lab)
    train = [examples(d, lab) for d in data.values() for lab in d.labels]
    if not _learnable(train):
        raise ValueError("no hay ningún partido etiquetado")
    for t, r in zip(train, end_rows(train)):
        t.end_rows = r
    tables = {"X": [t.X for t in train], "H": [t.H for t in train], "E": [t.end_rows.X for t in train], "L": [t.end_rows.X_last for t in train]}
    arrays = {"keys": np.array([t.key for t in train]), "digests": np.array([t.digest for t in train])}
    for k, v in tables.items():
        arrays |= {k: pd.concat(v).to_numpy(np.float32), f"{k}_cols": np.array(v[0].columns, dtype=str), f"{k}_n": np.array([len(x) for x in v])}
    arrays |= {"y": np.concatenate([t.y for t in train]), "ys": np.concatenate([t.ys for t in train]),
               "e": np.concatenate([t.end_rows.y for t in train]), "tail": np.concatenate([t.end_rows.tail for t in train])}
    np.savez_compressed(path, **arrays)
    return len(arrays["tail"])


def load_bundled(path: Path | None = None) -> list[Train]:
    path = path or BUNDLED
    if not path.exists():
        return []
    with np.load(path) as z:
        z = {k: z[k] for k in z.files}
    cut = {k: np.r_[0, np.cumsum(z[f"{k}_n"])] for k in "XHEL"}
    part = lambda k, i, v=None: (z[v] if v else pd.DataFrame(z[k], columns=z[f"{k}_cols"]))[cut[k][i]:cut[k][i + 1]]
    return [Train(part("X", i), part("X", i, "y"), part("H", i), part("H", i, "ys"), str(z["keys"][i]), str(z["digests"][i]),
                  ends.Rows(part("E", i), part("E", i, "e"), part("L", i), part("L", i, "tail"))) for i in range(len(z["keys"]))]


def _labelled(but: str | None = None, also: set[str] = frozenset()) -> list[MatchDir]:
    return [md for md in MatchDir.all() if md.id != but
            and ((md / "labels.json").exists() or (md / "review.json").exists() or md.id in also)
            and (md / "players.parquet").exists() and (md / "audio_hits.parquet").exists()]


def training_set(target: MatchData) -> list[Train]:
    """Todo lo que se sabe menos las etiquetas de partido entero del que se va a analizar (esas, por mitades)."""
    base = {t.key: t for t in load_bundled()}
    full = {key(target.md.id, k) for k in ("puntos", "extra")} if target.full else set()
    for md in _labelled():
        same = md.id == target.md.id
        try:
            new = [x for x in (target.labels if same else labels.of(md)) if key(md.id, x.kind) not in full
                   and getattr(base.get(key(md.id, x.kind)), "digest", None) != x.digest()]
            if new:
                d = target if same else load(md)
                base |= {(t := examples(d, x)).key: t for x in new}
        except (ValueError, OSError, KeyError):      # otro partido con ficheros dañados no puede parar este
            continue
    return [t for k, t in base.items() if k not in full]


@dataclass
class Prediction:
    prob: np.ndarray                                        # P(en juego) por instante
    p_serve: np.ndarray                                     # P(saque) por golpe de hf
    ends: list[tuple[tuple[float, float], ends.EndModel]]   # (tramo, modelo de finales que no lo ha visto)


def predict_all(target: MatchData, base: list[Train]) -> Prediction:
    out = Prediction(np.zeros(len(target.t)), np.zeros(len(target.hf)), [])
    ht, H = target.hf.t.to_numpy(), target.hf.drop(columns="t")

    def apply(train: list[Train], spans: list[tuple[float, float]]) -> None:
        if not _learnable(train):
            return
        m = fit(train)
        for s in spans:
            mi, mh = _in(target.t, s), _in(ht, s)
            out.prob[mi], out.p_serve[mh] = _mean(m.instant, target.X[mi]), _mean(m.serve, H[mh])
            out.ends.append((s, m.end))
    inf = float("inf")
    lab = target.full
    if lab is None:
        apply(base, [(-inf, inf)])
        return out
    a, b = lab.spans[0][0], lab.spans[-1][1]
    mid = (a + b) / 2
    for test, rest in (((a, mid), (mid, b)), ((mid, b), (a, mid))):
        apply([*base, examples(target, lab, rest)], [test])
    if (~_in(target.t, (a, b))).any():
        apply([*base, examples(target, lab)], [(-inf, a), (b, inf)])
    return out


def fix_ends(target: MatchData, pred: Prediction, pts: list[dict]) -> list[dict]:
    """Los puntos con el final corregido por el modelo de finales que toca a cada tramo."""
    t, X = ends.features(target.hits, target.pf, target.t, pred.prob)
    out = []
    for (a, b), m in sorted(pred.ends, key=lambda e: e[0]):
        out += m.adjust([p for p in pts if a <= p["start"] < b], t, X)
    return sorted(out, key=lambda p: p["start"])


def detect(video_id: str, params: PointParams = PointParams()) -> list[dict]:
    return find(video_id, params)["points"]


def find(video_id: str, params: PointParams = PointParams()) -> dict:
    """{"points": los puntos, "maybe": ratos sueltos en los que quizá falte uno (ver points.missed)}: lo que va en points.json."""
    target = load(MatchDir(video_id))
    base = training_set(target)
    if not _learnable(base) and not target.full:
        raise RuntimeError("no hay ningún partido etiquetado del que aprender a encontrar los puntos")
    pred = predict_all(target, base)
    pts = detect_points(target.t, pred.prob, target.hf, pred.p_serve, target.players, params)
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
            out[-1] = {**q, "end": max(q["end"], p["end"]), "p_serve": max(q["p_serve"], p["p_serve"]),
                       "p_ok": min(q["p_ok"], p["p_ok"])}
        else:
            out.append(p)
    maybe = [q for q in missed(target.t, pred.prob, out, target.hf.t.to_numpy(), pred.p_serve) if m.counts(q["start"] + 0.15)]
    return {"points": out, "maybe": maybe}
