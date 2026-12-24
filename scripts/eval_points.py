"""Evalúa la detección de puntos «dejando un partido fuera»: cada partido con etiquetas se analiza con lo aprendido
solo de los demás, que es lo que pasa al meter un vídeo nuevo.

uso: uv run python scripts/eval_points.py [--etiquetas fichero.json] [--propio] [--detalle] [id…]

--etiquetas  etiquetas que no están en data/ (formato en padel/events/labels.py: from_file)
--propio     además, por trozos: lo aprendido de los demás y del resto del propio partido (lo que se gana al corregir)
--detalle    lista los puntos que fallan

«Bien del todo»: encontrado, con el inicio a menos de 1,5 s y el final a menos de 3 s. Los inicios y finales que
nadie ha confirmado (ver labels.py) no cuentan ni a favor ni en contra.
"""
import argparse
import multiprocessing as mp
import os
from pathlib import Path

# van 4 procesos a la vez: con un hilo por núcleo cada uno se estorban, y mucho si el ordenador está con otra cosa
os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 4) // 4)))
os.environ.setdefault("OMP_WAIT_POLICY", "passive")

import numpy as np

from padel.config import MatchDir
from padel.events import model as M
from padel.events.labels import Labels, from_file
from padel.events.points import PointParams, detect_points
from padel.events.rallies import _iou, evaluate
from padel.review import UNSURE

START_S, END_S, BLOCKS, INF = 1.5, 3.0, 4, float("inf")
DATA: dict[str, M.MatchData] = {}
TRAIN: dict[str, list[M.Train]] = {}


def load(a: tuple[str, Path | None]) -> tuple[str, M.MatchData, list[M.Train]]:
    vid, extra = a
    d = M.load(MatchDir(vid))
    if extra and (lab := from_file(vid, extra)):
        lab.kind = "extra"
        d.labels.append(lab)
    return vid, d, [M.examples(d, lab) for lab in d.labels]


def score(pts: list[dict], lab: Labels) -> dict:
    inside = lambda p: any(a <= (p["start"] + p["end"]) / 2 <= b for a, b in lab.spans)
    T, P = lab.rallies, [p for p in pts if inside(p)]
    spans = [(p["start"], p["end"]) for p in P]
    # con falta de primer saque vale el punto desde cualquiera de los dos saques: cada uno se empareja por donde mejor casa
    tries = [[(a, r["end"]) for a in (r["start"], r.get("second")) if a is not None] for r in T]
    e = evaluate(spans, [max(c, key=lambda x: max((_iou(q, x) for q in spans), default=0.0)) for c in tries])
    good = set()
    out = {"n": len(T), "tp": e["tp"], "extra": len(e["false"]), "start": 0, "end": 0, "good": 0, "bad": []}
    out["bad"] += [f"falta {a:.0f}–{b:.0f}" for a, b in e["missed"]] + [f"sobra {a:.0f}–{b:.0f}" for a, b in e["false"]]
    for i, j in e["matches"]:
        p, r = P[i], T[j]
        # si hubo falta de primer saque vale empezar en cualquiera de los dos
        near = [p["start"] - r["start"]] + ([p["own_start"] - r["start"], p["start"] - r["second"]] if r.get("second") else [])
        ds, de = min(near, key=abs) if r.get("start_ok", True) else 0.0, p["end"] - r["end"] if r.get("end_ok", True) else 0.0
        out["start"] += abs(ds) > START_S
        out["end"] += abs(de) > END_S
        if abs(ds) <= START_S and abs(de) <= END_S:
            out["good"] += 1
            good.add(i)
        if abs(ds) > START_S or abs(de) > END_S:
            out["bad"].append(f"{r['start']:.0f}: inicio {ds:+.1f} final {de:+.1f}")
    # puntos por los que la revisión preguntaría, y qué tal están los demás
    doubt = {i for i, p in enumerate(P) if p.get("p_ok", 1.0) < UNSURE}
    out |= {"pts": len(P), "asked": len(doubt), "caught": len(doubt - good), "quiet_good": len(good - doubt)}
    return out


def predict(a: tuple[str, int | None]):
    """Predicción de un partido entero (None) o de su trozo k, aprendiendo también del resto."""
    vid, k = a
    d, base = DATA[vid], [t for v, ts in TRAIN.items() if v != vid for t in ts]
    if k is None:
        span = (-INF, INF)
    else:
        q = np.quantile([r["start"] for x in d.labels for r in x.rallies], np.linspace(0, 1, BLOCKS + 1)) - 3
        q[0], q[-1] = -INF, INF
        span = (q[k], q[k + 1])
        base += [M.examples(d, x, r) for x in d.labels for r in ((-INF, span[0] - 15), (span[1] + 15, INF)) if r[0] < r[1]]
    m = M.fit([t for t in base if len(t.y)])
    p = M.Prediction(M._mean(m.instant, d.X), M._mean(m.serve, d.hf.drop(columns="t")), [((-INF, INF), m.end)])
    return a, span, p.prob, p.p_serve, [q for q in M.fix_ends(d, p, detect_points(d.t, p.prob, d.hf, p.p_serve, d.players))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--etiquetas", type=Path)
    ap.add_argument("--propio", action="store_true")
    ap.add_argument("--detalle", action="store_true")
    ap.add_argument("--guardar", type=Path, help="carpeta donde dejar las probabilidades, para probar parámetros")
    o = ap.parse_args()
    import json
    also = set(json.loads(o.etiquetas.read_text())) if o.etiquetas else set()
    ctx = mp.get_context("fork")
    with ctx.Pool(4) as pool:
        for vid, d, tr in pool.map(load, [(md.id, o.etiquetas) for md in M._labelled(also=also)], chunksize=1):
            if d.labels:
                DATA[vid], TRAIN[vid] = d, tr
                for x in d.labels:
                    for r in x.rallies:
                        if r.get("first_serve_fault") and (s := d.hf.t[M.serve_targets([r], d.hf)]).size > 1:
                            r["second"] = float(s.iloc[-1]) - PointParams().pre
    ids = o.ids or list(DATA)
    with ctx.Pool(4) as pool:
        res = pool.map(predict, [(v, k) for v in ids for k in ([None, *range(BLOCKS)] if o.propio else [None])], chunksize=1)
    total = {}
    for vid in ids:
        for name, part in (("sin haberlo visto", [r for r in res if r[0] == (vid, None)]),
                           ("aprendiendo también del resto", [r for r in res if r[0][0] == vid and r[0][1] is not None])):
            if not part:
                continue
            pts = [p for _, (a, b), *_, ps in part for p in ps if a <= p["start"] < b]
            for x in DATA[vid].labels:
                s = score(pts, x)
                print(f"{vid[:8]} {x.kind:10s} {name}: {s['tp']}/{s['n']} encontrados, {s['extra']} de más, inicio mal {s['start']}, "
                      f"final mal {s['end']}, bien del todo {s['good']}/{s['n']}", flush=True)
                if o.detalle:
                    print("     " + "; ".join(s["bad"]))
                t = total.setdefault(name, dict.fromkeys(("n", "tp", "extra", "good", "pts", "asked", "caught", "quiet_good"), 0))
                for c in t:
                    t[c] += s[c]
            if o.guardar:
                o.guardar.mkdir(exist_ok=True)
                np.savez(o.guardar / f"{vid[:8]}_{'solo' if 'visto' in name else 'propio'}.npz", prob=part[0][2], p_serve=part[0][3])
    for name, t in total.items():
        print(f"TOTAL {name}: {t['tp']}/{t['n']} encontrados, {t['extra']} de más, "
              f"bien del todo {t['good']}/{t['n']} ({t['good'] / t['n']:.0%})")
        rest = t["pts"] - t["asked"]
        print(f"      preguntaría por {t['asked']} de {t['pts']} ({t['caught']} con algo mal); de los otros {rest}, "
              f"bien del todo {t['quiet_good']} ({t['quiet_good'] / max(rest, 1):.0%})")


if __name__ == "__main__":
    main()
