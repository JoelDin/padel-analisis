"""Puntos dudosos: qué le pregunta la herramienta al usuario y cómo se aplican sus respuestas.

data/<id>/review.json  {"<inicio del punto detectado>": {"verdict": "ok"|"no", "start": s, "end": s,
                                                           "splits": [s, ...], "ends": [s, ...], "winner": "A"|"B"}}
"splits" parte el tramo en varios puntos; "ends" son finales de los puntos de en medio (lo que hay entre ese
final y el siguiente corte es tiempo muerto y no sale en el vídeo); "end" es el final del último.
Las respuestas nunca tocan points.json (lo que se detectó): se aplican encima al montar el vídeo y el
marcador, así que se pueden volver a detectar los puntos sin perderlas (se emparejan por solape).
"""

import json

from padel.config import MatchDir

LONG_S = 45.0
MIN_PIECE_S = 1.0         # un trozo más corto que esto al partir no es un punto (dos marcas casi en el mismo sitio)
SHORT_S = 3.0
NO_SERVE, NO_SERVE_MAX_S = 0.2, 10.0      # sin saque claro y corto (los largos sin saque suelen ser puntos de verdad)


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
        if why:
            out.append({"n": i + 1, "key": key(p), "start": p["start"], "end": p["end"], "why": why,
                        "answer": _answer_for(p, review)})
    return out


def apply(md: MatchDir) -> list[tuple[float, float]]:
    """Tramos finales de los puntos: lo detectado con las respuestas del usuario aplicadas."""
    review = load(md)
    match = md.match
    segs = []
    for p in detected(md):
        if not match.counts(p["start"] + 0.15):     # fuera de los sets (calentamiento, descansos)
            continue
        r = _answer_for(p, review) or {}
        if r.get("verdict") == "no":
            continue
        a, b = r.get("start", p["start"]), r.get("end", p["end"])
        cuts = [a] + sorted(s for s in r.get("splits", []) if a < s < b) + [b]
        ends = sorted(r.get("ends", []))
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            e = next((x for x in ends if c0 < x < c1), c1)
            if e - c0 >= MIN_PIECE_S:
                segs.append((c0, e))
    return sorted(segs)
