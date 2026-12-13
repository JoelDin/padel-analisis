"""Evalúa la detección de puntos completa (en juego + saques + unión de saques repetidos) contra las
etiquetas del set 1, entrenando con una mitad y midiendo con la otra (en los dos sentidos).

uso: PADEL_MATCH=<id> uv run python scripts/eval_points.py [players.parquet]
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from padel.events.features import audio_features, grid, labels_on_grid, player_features, player_frames
from padel.events.points import PointParams, detect_points, hit_features, serve_targets
from padel.events.rallies import SegParams, evaluate

D = "data/" + os.environ["PADEL_MATCH"]
T0, T1, MID = 60.0, 2345.0, 1200.0
R = [r for r in json.load(open(D + "/labels.json"))["rallies"] if r["start"] >= 62]
L = [(r["start"], r["end"]) for r in R]
h = pd.read_parquet(D + "/audio_hits.parquet")
pl = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".parquet") else D + "/players.parquet")
pl = pl[pl.t < T1 + 15]

t = grid(T1)
t = t[t >= T0]
X = pd.concat([audio_features(t, h), player_features(t, player_frames(pl))], axis=1)
y = labels_on_grid(t, L)
hf = hit_features(h, pl)
hf = hf[(hf.t >= T0) & (hf.t < T1)].reset_index(drop=True)
ys = serve_targets(R, hf)
HF = hf.drop(columns="t")

prob, p_serve = np.zeros(len(t)), np.zeros(len(hf))
for tr, te in [(t < MID, t >= MID), (t >= MID, t < MID)]:
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15).fit(X[tr], y[tr])
    prob[te] = clf.predict_proba(X[te])[:, 1]
for tr, te in [(hf.t < MID, hf.t >= MID), (hf.t >= MID, hf.t < MID)]:
    c = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=8,
                                       min_samples_leaf=10).fit(HF[tr], ys[tr])
    p_serve[te.to_numpy()] = c.predict_proba(HF[te])[:, 1]

pred_s = p_serve >= 0.4
print(f"saques: TP {(pred_s & ys).sum()} FP {(pred_s & ~ys).sum()} FN {(~pred_s & ys).sum()} (de {ys.sum()})")


def show(name, pts):
    e = evaluate([(d["start"], d["end"]) if isinstance(d, dict) else d for d in pts], L)
    print(f"{name:34s} {e['tp']}/{len(L)} falsos {e['n_pred'] - e['tp']:2d} inicio±{e['start_abs_med']:.2f} fin±{e['end_abs_med']:.2f}"
          f" tiempo cubierto {e['time_recall']:.3f} sobrante {1 - e['time_precision']:.3f}"
          f"  fallados {[round(a) for a, _ in e['missed']]}  falsos {[round(a) for a, _ in e['false']]}")
    return e


variants = {
    "base": PointParams(),
    "sin unir saques": PointParams(merge_offset=99),
    "falta máx 7": PointParams(max_fault_dur=7),
    "falta máx 12": PointParams(max_fault_dur=12),
    "falta sin límite": PointParams(max_fault_dur=999),
    "descartar sin saque": PointParams(drop_no_serve=True),
    "umbral saque 0.25": PointParams(serve_thr=0.25),
    "umbral saque 0.6": PointParams(serve_thr=0.6),
    "silencio 2.5": PointParams(serve_gap=2.5),
    "seg umbral 0.4": PointParams(seg=SegParams(threshold=0.4)),
    "sin continuar": PointParams(continue_gap=0),
    "continuar 3.2": PointParams(continue_gap=3.2),
    "sin mirar atrás": PointParams(lookback=0.5),
    "mirar atrás 5": PointParams(lookback=5.0),
    "sin saques sueltos": PointParams(orphan_thr=2),
    "saques sueltos 0.5": PointParams(orphan_thr=0.5),
    "saques sueltos 0.9": PointParams(orphan_thr=0.9),
    "unir con margen 0.3": PointParams(merge_offset=0.3),
    "unir con margen 0.5": PointParams(merge_offset=0.5),
}
for name, pp in variants.items():
    show(name, detect_points(t, prob, h, hf, p_serve, pl, pp))

if "--debug" in sys.argv:
    faults = [r["start"] for r in R if r.get("first_serve_fault")]
    pts = detect_points(t, prob, h, hf, p_serve, pl, PointParams(merge_offset=99))
    from padel.events.serve import merge_repeated_serves
    m = merge_repeated_serves([(d["start"], d["end"]) for d in pts], pl, min_offset=0.0)
    for f in faults:
        near = [d for d in pts if f - 3 <= d["start"] <= f + 15]
        print(f"falta en {f:.0f}:", [(round(d["start"], 1), "cerca" if d["near"] else "lejos", round(d["x"], 2), d["half"])
                                    for d in near])
    for d in merge_repeated_serves([(d["start"], d["end"]) for d in pts], pl, min_offset=0.5):
        if d["start"] < 260 or 570 < d["start"] < 760:
            print(round(d["start"], 1), "cerca" if d["near"] else "lejos", round(d["x"], 2), d["half"], d["repeats"])
    print("todos:")
    for d in pts:
        if d["start"] < 400:
            print(" ", round(d["start"], 1), "cerca" if d["near"] else "lejos", round(d["x"], 2), round(d["p_near"], 2))
    print("detalle:")
    for d in detect_points(t, prob, h, hf, p_serve, pl):
        if 1195 < d["start"] < 1260:
            print(" ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()})
    for i in np.flatnonzero((hf.t > 1200) & (hf.t < 1250)):
        print("  golpe", round(hf.t[i], 2), "z", round(hf.z[i]), "p_saque", round(p_serve[i], 2), "since", round(hf.since[i], 2))
    m = (t > 1225) & (t < 1245)
    print("  prob", list(zip(t[m], prob[m].round(2))))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    cols = ["t", "z", "since", "until", "n_prev3", "n_prev6", "b_speed", "b_n_near", "b_n_far", "b_near_back", "b_far_back",
            "b_near_front", "b_far_front", "b_serve_near", "b_serve_far"]
    q = hf.assign(p=p_serve, y=ys)
    print("saques no detectados:"); print(q[(q.y) & (q.p < 0.4)][cols + ["p"]].round(2).to_string())
    print("falsos saques:"); print(q[(~q.y) & (q.p >= 0.4)][cols + ["p"]].round(2).to_string())
    print("mediana saques:"); print(q[q.y][cols].median().round(2).to_dict())
    from padel.render.cut import PRE_S as PRE, POST_S as POST
    pts = detect_points(t, prob, h, hf, p_serve, pl)
    e = evaluate([(d["start"], d["end"]) for d in pts], L)
    print(f"con márgenes del recorte ({PRE}s antes, {POST}s después):")
    for i, j in e["matches"]:
        a, b = pts[i]["start"], pts[i]["end"]
        la, lb = L[j]
        if a - PRE > la + 0.05 or b + POST < lb - 0.05:
            print(f"  etiqueta {la:7.1f}-{lb:7.1f}  detectado {a:7.1f}-{b:7.1f}  falta inicio {max(0, a - PRE - la):.1f}s fin {max(0, lb - b - POST):.1f}s")
