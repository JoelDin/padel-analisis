"""Evalúa la detección de puntos completa (en juego + saques + unión de saques repetidos + final del punto)
contra lo etiquetado a mano, siempre con validación cruzada: cada trozo del tramo etiquetado se predice con
modelos entrenados solo con los demás trozos (nunca han visto sus etiquetas).

uso: PADEL_MATCH=<id> uv run python scripts/eval_points.py [2 3 5 8] [--variantes] [--finales]

Los números son en cuántos trozos partir (por defecto 2, por mitades). --variantes compara además los parámetros
de PointParams, y --finales lista los puntos cuyo final se va más de un segundo.
"""
import os
import sys

import numpy as np

from padel.config import MatchDir
from padel.events import model as M
from padel.events.points import PointParams, detect_points
from padel.events.rallies import SegParams, evaluate

VARIANTS = {
    "sin unir saques": PointParams(merge_offset=99),
    "falta máx 7": PointParams(max_fault_dur=7),
    "falta máx 12": PointParams(max_fault_dur=12),
    "descartar sin saque": PointParams(drop_no_serve=True),
    "umbral saque 0.25": PointParams(serve_thr=0.25),
    "umbral saque 0.6": PointParams(serve_thr=0.6),
    "silencio 2.5": PointParams(serve_gap=2.5),
    "seg umbral 0.4": PointParams(seg=SegParams(threshold=0.4)),
    "sin continuar": PointParams(continue_gap=0),
    "continuar 3.2": PointParams(continue_gap=3.2),
    "sin mirar atrás": PointParams(lookback=0.5),
    "sin saques sueltos": PointParams(orphan_thr=2),
    "saques sueltos 0.5": PointParams(orphan_thr=0.5),
    "unir con margen 0.5": PointParams(merge_offset=0.5),
}


def cross(d: M.MatchData, k: int) -> M.Prediction:
    """Predicción de todo el tramo etiquetado partido en k trozos, cada uno con lo aprendido de los demás."""
    a, b = d.labeled
    edges = np.linspace(a, b, k + 1)
    out = M.Prediction(np.zeros(len(d.t)), np.zeros(len(d.hf)), [])
    ht, H = d.hf.t.to_numpy(), d.hf.drop(columns="t")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = M.fit([M._examples(d, r) for r in ((a, lo), (hi, b)) if r[1] - r[0] > 1])
        mi, mh = M._in(d.t, (lo, hi)), M._in(ht, (lo, hi))
        out.prob[mi] = m.instant.predict_proba(d.X[mi])[:, 1]
        out.p_serve[mh] = m.serve.predict_proba(H[mh])[:, 1]
        out.ends.append(((lo, hi), m.end))
    return out


def show(name: str, d: M.MatchData, pts: list[dict]) -> np.ndarray:
    """Una línea de resultados; devuelve cuánto se va el final de cada punto etiquetado (NaN si no se encontró)."""
    pts = [p for p in pts if d.labeled[0] <= p["start"] < d.labeled[1]]
    e = evaluate([(p["start"], p["end"]) for p in pts], d.rallies)
    err = np.full(len(d.rallies), np.nan)
    for i, j in e["matches"]:
        err[j] = pts[i]["end"] - d.rallies[j][1]
    x = err[np.isfinite(err)]
    print(f"{name:22s} {e['tp']}/{len(d.rallies)} falsos {e['n_pred'] - e['tp']:2d} inicio±{e['start_abs_med']:.2f} "
          f"fin±{e['end_abs_med']:.2f} (media {np.abs(x).mean():.2f}; >1 s tarde {(x > 1).sum()}, pronto {(x < -1).sum()}; "
          f">2 s tarde {(x > 2).sum()}, pronto {(x < -2).sum()}) cubierto {e['time_recall']:.3f} "
          f"sobrante {1 - e['time_precision']:.3f}  fallados {[round(a) for a, _ in e['missed']]} "
          f"falsos {[round(a) for a, _ in e['false']]}", flush=True)
    return err


def main():
    d = M.load(MatchDir(os.environ["PADEL_MATCH"]))
    if not d.labeled:
        sys.exit("ese partido no tiene puntos etiquetados")
    for k in [int(a) for a in sys.argv[1:] if a.isdigit()] or [2]:
        pred = cross(d, k)
        s = pred.p_serve >= PointParams().serve_thr
        m = M._in(d.hf.t.to_numpy(), d.labeled)
        print(f"── en {k} trozos. Saques: bien {(s & d.ys)[m].sum()}, de más {(s & ~d.ys)[m].sum()}, "
              f"sin ver {(~s & d.ys)[m].sum()}")

        def points(pp=PointParams()):
            return detect_points(d.t, pred.prob, d.hits, d.hf, pred.p_serve, d.players, pp)
        old = show("sin corregir el final", d, points())
        new = show("con final corregido", d, M.fix_ends(d, pred, points()))
        gain = np.abs(old) - np.abs(new)
        gain = gain[np.isfinite(gain)]
        rng = np.random.default_rng(0)
        lo, hi = np.percentile(rng.choice(gain, (4000, len(gain))).mean(axis=1), [2.5, 97.5])
        print(f"   el error del final baja {gain.mean():.2f} s de media (intervalo del 95 %: {lo:.2f} a {hi:.2f})")
        if "--variantes" in sys.argv:
            for name, pp in VARIANTS.items():
                show(name, d, M.fix_ends(d, pred, points(pp)))
        if "--finales" in sys.argv:
            for (a, b), o, n in zip(d.rallies, old, new):
                if abs(n) > 1:
                    print(f"   punto {a:7.1f}–{b:7.1f}: el final se va {n:+.1f} s (antes {o:+.1f})")


if __name__ == "__main__":
    main()
