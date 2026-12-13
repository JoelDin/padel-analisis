"""Puntos dudosos: qué le pregunta la herramienta al usuario y cómo se aplican sus respuestas.

data/<id>/review.json  {"<inicio del punto detectado>": {"verdict": "ok"|"no", "start": s, "end": s,
                                                           "splits": [s, ...], "ends": [s, ...], "winner": "A"|"B"}}
"splits" parte el tramo en varios puntos; "ends" son finales de los puntos de en medio (lo que hay entre ese
final y el siguiente corte es tiempo muerto y no sale en el vídeo); "end" es el final del último.
Los puntos que el detector no vio se añaden a mano con clave "+<inicio>": {"added": true, "t0": s, "t1": s, ...}
(t0–t1 es el tramo propuesto al añadirlo; encima se aplican start/end/splits igual que en los detectados).
Las respuestas nunca tocan points.json (lo que se detectó): se aplican encima al montar el vídeo y el
marcador, así que se pueden volver a detectar los puntos sin perderlas (se emparejan por solape).
"""

import json

from padel.config import MatchDir

LONG_S = 45.0
MIN_PIECE_S = 1.0         # un trozo más corto que esto al partir no es un punto (dos marcas casi en el mismo sitio)
SHORT_S = 3.0
NO_SERVE, NO_SERVE_MAX_S = 0.2, 10.0      # sin saque claro y corto (los largos sin saque suelen ser puntos de verdad)


ADDED = "+"
ADDED_LEN_S = 10.0        # duración inicial de un punto añadido a mano (luego se ajusta con «acaba aquí»)


def added(review: dict) -> list[tuple[str, dict]]:
    return sorted(((k, r) for k, r in review.items() if k.startswith(ADDED)), key=lambda x: x[1]["t0"])


def key(p: dict) -> str:
    return f'{p["start"]:.2f}'


def load(md: MatchDir) -> dict:
    p = md / "review.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save(md: MatchDir, data: dict) -> None:
    tmp = (md / "review.json").with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(md / "review.json")


def detected(md: MatchDir) -> list[dict]:
    p = md / "points.json"
    return json.loads(p.read_text())["points"] if p.exists() else []


def _answer_for(p: dict, review: dict) -> dict | None:
    """La respuesta de este punto: la de su misma clave, o la de un punto revisado que se solape mucho
    (tras volver a detectar, los inicios se mueven unas décimas)."""
    if key(p) in review:
        return review[key(p)]
    for k, r in review.items():
        if k.startswith(ADDED):
            continue
        a, b = float(k), r.get("orig_end", float(k))
        inter = min(b, p["end"]) - max(a, p["start"])
        if inter > 0.6 * min(b - a, p["end"] - p["start"]):
            return r
    return None


def doubts(md: MatchDir) -> list[dict]:
    """Lo que la herramienta no tiene claro, con la pregunta para cada caso."""
    review = load(md)
    out = []
    for i, p in enumerate(detected(md)):
        dur = p["end"] - p["start"]
        why = []
        if p.get("p_serve", 1) < NO_SERVE and dur < NO_SERVE_MAX_S:
            why.append("no he visto un saque claro y es corto: ¿es un punto de verdad?")
        if dur > LONG_S:
            why.append(f"dura {dur:.0f} s: ¿son varios puntos juntos?")
        if dur < SHORT_S:
            why.append(f"dura {dur:.1f} s: ¿es un punto o solo una bola suelta?")
        ans = _answer_for(p, review)
        if ans and not why:
            why.append("corregido a mano")
        if why:
            out.append({"n": i + 1, "key": key(p), "start": p["start"], "end": p["end"], "why": why,
                        "answer": _answer_for(p, review)})
    for k, r in added(review):
        out.append({"n": "nuevo", "key": k, "start": r["t0"], "end": r["t1"], "added": True,
                    "why": ["añadido a mano: pon dónde empieza y acaba (o «Borrar mi respuesta» para quitarlo)"],
                    "answer": r})
    return sorted(out, key=lambda d: d["start"])


def start_here(md: MatchDir, t: float) -> str:
    """«Aquí empieza un punto»: si t cae dentro de un punto detectado, se parte ahí (dos puntos que se habían
    juntado); si no, es un punto que no se detectó y se añade. Devuelve la clave de lo que se ha tocado."""
    review = load(md)
    for p in detected(md):
        r = dict(_answer_for(p, review) or {"verdict": "ok"})
        a, b = r.get("start", p["start"]), max(r.get("end", p["end"]), p["end"])
        if r.get("verdict") == "no" or not a + MIN_PIECE_S < t < b - MIN_PIECE_S:
            continue
        if "end" in r and t >= r["end"]:        # después del final marcado: ese final pasa a ser de en medio
            r["ends"] = sorted(r.get("ends", []) + [r.pop("end")])
        r.update(verdict="ok", splits=sorted(r.get("splits", []) + [t]), orig_end=p["end"])
        review[key(p)] = r
        save(md, review)
        return key(p)
    k = f"{ADDED}{t:.2f}"
    review[k] = {"added": True, "verdict": "ok", "t0": t, "t1": t + ADDED_LEN_S}
    save(md, review)
    return k


def apply(md: MatchDir) -> list[tuple[float, float]]:
    """Tramos finales de los puntos: lo detectado con las respuestas del usuario aplicadas."""
    review = load(md)
    match = md.match
    segs = []
    todo = [(p, _answer_for(p, review) or {}) for p in detected(md)]
    todo += [({"start": r["t0"], "end": r["t1"]}, r) for _, r in added(review)]
    for p, r in todo:
        if not r.get("added") and not match.counts(p["start"] + 0.15):     # fuera de los sets (calentamiento, descansos)
            continue
        if r.get("verdict") == "no":
            continue
        a, b = r.get("start", p["start"]), r.get("end", p["end"])
        ends = sorted(r.get("ends", []))
        late = [s for s in r.get("splits", []) if s >= b]
        if "end" in r and late:     # partido después de marcar el final: ese final es el de un punto de en medio
            ends = sorted(ends + [b])
            b = max(p["end"], *late)
        cuts = [a] + sorted(s for s in r.get("splits", []) if a < s < b) + [b]
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            e = next((x for x in ends if c0 < x < c1), c1)
            if e - c0 >= MIN_PIECE_S:
                segs.append((c0, e))
    return sorted(segs)
