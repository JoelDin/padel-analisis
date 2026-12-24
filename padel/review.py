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
import math

from padel.config import MatchDir, write_atomic

LONG_S = 45.0
MIN_PIECE_S = 1.0         # un trozo más corto que esto al partir no es un punto (dos marcas casi en el mismo sitio)
SHORT_S = 3.0
UNSURE = 0.6              # P(está bien puesto) por debajo de la que se pregunta: entre 0,6 y 0,7 están tan bien como la media
BLIND = 0.05              # P(saque) por debajo de la que se pregunta aunque el resto cuadre: suele ser un rally partido o un saque sin oír
TINY_S = 2.0
# lo que se preguntaba de los puntos detectados con versiones anteriores, que no traen esa probabilidad
NO_SERVE, NO_SERVE_MAX_S = 0.2, 10.0      # sin saque claro y corto (los largos sin saque suelen ser puntos de verdad)

ADDED = "+"
ADDED_LEN_S = 10.0        # duración inicial de un punto añadido a mano (luego se ajusta con «acaba aquí»)
SAME = 0.6                # parte del punto que tiene que coincidir para que una respuesta de antes sea la suya
NEAR_S = 2.0              # s que puede moverse el inicio de un «sigue el punto anterior» al volver a detectar


def _num(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def _clean(k: str, r) -> dict | None:
    """La respuesta sin tiempos imposibles (vacíos, texto…); None si no se puede saber de qué punto es."""
    t = _num_key(k)
    if t is None or not isinstance(r, dict):
        return None
    out = dict(r)
    for f in ("start", "end", "orig_end", "t0", "t1"):
        if f in out and _num(out[f]) is None:
            del out[f]
    for f in ("splits", "ends"):
        if f in out:
            out[f] = sorted(x for x in out[f] or [] if _num(x) is not None)
    if k.startswith(ADDED):
        out["added"] = True
        out.setdefault("t0", t)
        if out.get("t1", -1.0) <= out["t0"]:
            out["t1"] = out["t0"] + ADDED_LEN_S
    return out


def _num_key(k: str) -> float | None:
    try:
        t = float(k.removeprefix(ADDED))
    except ValueError:
        return None
    return t if math.isfinite(t) else None


def added(review: dict) -> list[tuple[str, dict]]:
    out = [(k, _clean(k, r)) for k, r in review.items() if k.startswith(ADDED)]
    return sorted(((k, r) for k, r in out if r), key=lambda x: x[1]["t0"])


def key(p: dict) -> str:
    return f'{p["start"]:.2f}'


def load(md: MatchDir) -> dict:
    p = md / "review.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save(md: MatchDir, data: dict) -> None:
    write_atomic(md / "review.json", json.dumps(data, indent=1))


def detected(md: MatchDir) -> list[dict]:
    p = md / "points.json"
    return json.loads(p.read_text())["points"] if p.exists() else []


def maybe(md: MatchDir) -> list[dict]:
    """Ratos en los que quizá falte un punto: solo cuentan si el usuario dice que sí."""
    p = md / "points.json"
    return json.loads(p.read_text()).get("maybe", []) if p.exists() else []


def overlap(a0: float, a1: float, b0: float, b1: float) -> tuple[float, float]:
    """(segundos en común, parte en común de los dos juntos)"""
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    return inter, inter / max(1e-6, max(a1, b1) - min(a0, b0))


def assign(points: list[dict], review: dict) -> tuple[dict[str, tuple[str, dict]], list[tuple[str, dict]]]:
    """De quién es cada respuesta: ({clave del punto: (clave de la respuesta, respuesta)}, las que no son de
    ningún punto detectado). Primero las de su misma clave; tras volver a detectar, los inicios se mueven unas
    décimas y se emparejan por solape. Cada respuesta es de un solo punto (dos puntos con los mismos cortes
    saldrían repetidos), menos «no es un punto», que vale para todo lo que caiga en ese tramo."""
    keys = {key(p) for p in points}
    out, pairs, loose = {}, [], []
    for k, r in review.items():
        if k.startswith(ADDED) or (r := _clean(k, r)) is None:
            continue
        if k in keys:
            out[k] = (k, r)
            continue
        a, b = float(k), r.get("orig_end", r.get("end", float(k)))
        found = []
        for p in points:
            inter, iou = overlap(a, b, p["start"], p["end"])
            if r.get("verdict") == "join" and abs(p["start"] - a) > NEAR_S:     # ahora ya sale entero: no se une a otro
                continue
            if inter > SAME * (p["end"] - p["start"] if r.get("verdict") == "no" else min(b - a, p["end"] - p["start"])):
                found.append((iou, key(p)))
        if not found:
            loose.append((k, r))
        elif r.get("verdict") == "no":
            pairs += [(iou, q, k, r) for iou, q in found]
        else:                       # si su punto ya tiene una respuesta más nueva, la vieja no pasa al de al lado
            iou, q = max(found)
            pairs.append((iou, q, k, r))
    for _, q, k, r in sorted(pairs, key=lambda x: -x[0]):
        out.setdefault(q, (k, r))
    return out, loose


def _edited(r: dict) -> bool:
    return r.get("verdict") not in ("no", "join") and any(r.get(f) not in (None, []) for f in ("start", "end", "splits"))


def _loose_point(k: str, r: dict) -> dict:
    a = float(k)
    b = r.get("orig_end", r.get("end", a))
    return {"start": a, "end": b if b > a else a + ADDED_LEN_S}


def unsure(p: dict) -> str | None:
    """Por qué se duda de un punto detectado (con `p_ok`), o None."""
    if p["p_ok"] < UNSURE:
        return "no tengo claro dónde empieza o acaba: ¿está bien puesto?"
    if p.get("p_serve", 1) < BLIND:
        return "no he visto el saque: ¿empieza aquí, o es parte del punto anterior?"
    return None


def doubts(md: MatchDir) -> list[dict]:
    """Lo que la herramienta no tiene claro, con la pregunta para cada caso."""
    review, points, match = load(md), detected(md), md.match
    ans, loose = assign(points, review)
    out = []
    for i, p in enumerate(points):
        a = ans.get(key(p), (None, None))[1]
        if a is None and not _in_match(match, p["start"]):      # fuera de los sets: no saldrá, no hay nada que decidir
            continue
        dur = p["end"] - p["start"]
        why = []
        if "p_ok" in p:
            if w := unsure(p):
                why.append(w)
        elif p.get("p_serve", 1) < NO_SERVE and dur < NO_SERVE_MAX_S:
            why.append("no he visto un saque claro y es corto: ¿es un punto de verdad?")
        if dur > LONG_S:
            why.append(f"dura {dur:.0f} s: ¿son varios puntos juntos?")
        if dur < (TINY_S if "p_ok" in p else SHORT_S):
            why.append(f"dura {dur:.1f} s: ¿es un punto o solo una bola suelta?")
        if a and not why:
            why.append("corregido a mano")
        if why:
            out.append({"n": i + 1, "key": key(p), "start": p["start"], "end": p["end"], "why": why, "answer": a,
                        "blind": p.get("p_serve", 1) < BLIND})      # se enseña también lo de antes
    ask = {key(p): p for p in maybe(md)}
    answers = dict(loose)
    for k, p in ask.items():
        if k in answers or _in_match(match, p["start"]):
            out.append({"n": "?", "key": k, "start": p["start"], "end": p["end"], "maybe": True, "answer": answers.get(k),
                        "why": ["he visto un saque y nada más: ¿es un punto (doble falta, resto a la red…)?" if "p_serve" in p
                                else "parece que se juega y no he encontrado el saque: ¿me he dejado un punto?"]})
    for k, r in loose:
        if _edited(r) and k not in ask:
            p = _loose_point(k, r)
            out.append({"n": "nuevo", "key": k, "start": p["start"], "end": p["end"], "answer": r,
                        "why": ["lo ajustaste a mano y ahora no se detecta: se usa lo que marcaste"]})
    for k, r in added(review):
        out.append({"n": "nuevo", "key": k, "start": r["t0"], "end": r["t1"], "added": True,
                    "why": ["añadido a mano: pon dónde empieza y acaba (o «Borrar» para quitarlo)"],
                    "answer": r})
    return sorted(out, key=lambda d: d["start"])


def put(md: MatchDir, k: str, ans: dict | None) -> None:
    """Guarda (o borra, con None) la respuesta del punto `k`, aunque la que tenía viniera de antes de volver a
    detectar los puntos y estuviera guardada con otra clave."""
    review, points = load(md), detected(md)
    old = assign(points, review)[0].get(k, (k, None))[0]
    prev = review.get(k)
    if old != k and ans is None and review[old].get("verdict") == "no":
        others = sum(1 for o, _ in assign(points, review)[0].values() if o == old)
        if others > 1:              # ese «no» vale para varios puntos: solo se quita de este
            review[k] = {"verdict": "ok", "orig_end": next(p["end"] for p in points if key(p) == k)}
            return save(md, review)
    if old != k and review[old].get("verdict") != "no" or ans is None:
        review.pop(old, None)
    if ans is None:
        review.pop(k, None)
    else:
        ans = {f: v for f, v in ans.items() if v is not None}
        end = next((p["end"] for p in points + maybe(md) if key(p) == k), None)
        if end is not None:
            ans["orig_end"] = end
        if k.startswith(ADDED) and prev is not None:       # el tramo propuesto al añadirlo no se pierde
            ans = {**{f: v for f, v in (_clean(k, prev) or {}).items() if f in ("added", "t0", "t1")}, **ans}
        elif not k.startswith(ADDED) and prev is not None and "orig_end" in prev:
            ans.setdefault("orig_end", prev["orig_end"])
        review[k] = ans
    save(md, review)


def start_here(md: MatchDir, t: float) -> str:
    """«Aquí empieza un punto»: si t cae dentro de un punto detectado, se parte ahí (dos puntos que se habían
    juntado); si no, es un punto que no se detectó y se añade. Devuelve la clave de lo que se ha tocado."""
    if _num(t) is None or t < 0:
        raise ValueError("ese momento no está en el vídeo")
    review, points = load(md), detected(md)
    ans = assign(points, review)[0]
    for p in points:
        r = dict(ans.get(key(p), (None, {"verdict": "ok"}))[1])
        a, b = r.get("start", p["start"]), max(r.get("end", p["end"]), p["end"])
        if r.get("verdict") == "no" or not a + MIN_PIECE_S < t < b - MIN_PIECE_S:
            continue
        if r.get("verdict") == "join":          # no era parte del anterior: empieza aquí
            put(md, key(p), {"verdict": "ok", "start": t})
            return key(p)
        if "end" in r and t >= r["end"]:        # después del final marcado: ese final pasa a ser de en medio
            r["ends"] = sorted(r.get("ends", []) + [r.pop("end")])
        r.update(verdict="ok", splits=sorted({*r.get("splits", []), t}))
        put(md, key(p), r)
        return key(p)
    k = f"{ADDED}{t:.2f}"
    if k not in review:
        review[k] = {"added": True, "verdict": "ok", "t0": t, "t1": t + ADDED_LEN_S}
    save(md, review)
    return k


def _in_match(match, t: float) -> bool:
    """¿Es del partido un punto que empieza en t? (no es calentamiento, descanso…)"""
    return match.counts(t + 0.15) and t >= match.start_time - 1.0


def _pieces(p: dict, r: dict) -> list[tuple[float, float]]:
    """Los tramos de un punto detectado (o añadido) con su respuesta aplicada."""
    a, b = r.get("start", p["start"]), r.get("end", p["end"])
    ends = r.get("ends", [])
    if b - a < MIN_PIECE_S:             # marcas que no cuadran: el punto no puede desaparecer sin decir nada
        length = min(max(p["end"] - p["start"], MIN_PIECE_S), ADDED_LEN_S)
        if "start" in r and "end" in r:
            a, b = (b, a) if a - b >= MIN_PIECE_S else (p["start"], p["end"])      # puestas al revés
        elif "start" in r:              # empieza después de donde se creía que acababa
            b = min([x for x in r.get("splits", []) + ends if x >= a + MIN_PIECE_S], default=a + length)
        elif "end" in r:                # acaba antes de donde se creía que empezaba
            a = max(0.0, b - length)
    late = [s for s in r.get("splits", []) if s >= b]
    if "end" in r and late:             # partido después de marcar el final: ese final es el de un punto de en medio
        ends = sorted(ends + [b])
        b = max(p["end"], *late)
    cuts = [a] + [s for s in r.get("splits", []) if a < s < b] + [b]
    out = []
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        e = next((x for x in ends if c0 < x < c1), c1)
        if e - c0 >= MIN_PIECE_S:
            out.append((c0, e))
    return out


def apply(md: MatchDir) -> list[tuple[float, float]]:
    """Tramos finales de los puntos: lo detectado con las respuestas del usuario aplicadas."""
    review, points, match = load(md), detected(md), md.match
    ans, loose = assign(points, review)
    auto, hand, tail = [], [], []       # tal como se detectaron | tocados por el usuario | «sigue el punto anterior»
    for p in points:
        r = ans.get(key(p), (None, {}))[1]
        if r.get("verdict") == "no" or not _in_match(match, r.get("start", p["start"])):
            continue
        if r.get("verdict") == "join":
            tail.append((p["start"], p["end"]))
        else:
            (hand if _edited(r) else auto).extend(_pieces(p, r))
    hand += [s for k, r in loose if _edited(r) and _in_match(match, r.get("start", float(k)))
             for s in _pieces(_loose_point(k, r), r)]
    # un «sí, es un punto» que al volver a detectar se ha quedado sin nada encima: el usuario lo vio, así que está
    for k, r in loose:
        p = _loose_point(k, r)
        if r.get("verdict") == "ok" and not _edited(r) and _in_match(match, p["start"]) \
                and not any(overlap(p["start"], p["end"], c, d)[0] > MIN_PIECE_S for c, d in auto + hand):
            hand.append((p["start"], p["end"]))
    for _, r in added(review):
        if r.get("verdict") == "no":
            continue
        p = {"start": r["t0"], "end": r["t1"]}
        if "end" not in r:              # aún sin marcar dónde acaba: no puede comerse el punto siguiente…
            a = r.get("start", p["start"])
            p["end"] = min([p["end"]] + [c for c, _ in auto + hand if c >= a + MIN_PIECE_S])
            if not _edited(r) and any(overlap(a, p["end"], c, d)[0] > SAME * (p["end"] - a) for c, d in auto + hand):
                continue                # …ni repetir uno que ahora sí se detecta
        hand += _pieces(p, r)
    # lo que marcó el usuario manda: de un punto detectado encima solo queda lo que sobresalga, si es bastante
    for a, b in hand:
        rest = []
        for c, d in auto:
            if overlap(a, b, c, d)[0] < min(1.0, (d - c) / 2):      # se rozan: al montar el vídeo no se repite nada
                rest.append((c, d))
            else:
                rest += [(x, y) for x, y in ((c, a), (b, d)) if y - x >= SHORT_S]
        auto = rest
    out = sorted({*auto, *hand})
    for a, b in sorted(tail):           # el anterior se alarga hasta aquí; si no hay ninguno, es un punto suelto
        i = max((i for i, (c, _) in enumerate(out) if c < a), default=None)
        if i is None:
            out.insert(0, (a, b))
        else:
            out[i] = (out[i][0], max(out[i][1], b))
    return out
