"""Marcador del partido a partir de los puntos detectados y de quién ganó cada uno.

Lo que se sabe de cada punto:
- del vídeo: desde qué lado se saca (el que tiene un jugador en la red) y por qué mitad (el sacador a la
  derecha o a la izquierda de la línea central → si la suma de puntos del juego es par o impar);
- del usuario (pestaña «¿Quién ganó?»): qué pareja ganó el punto y, si quiere, quién lo terminó y cómo.

El decodificador (engine.decode_match) busca la secuencia de marcadores más coherente con todo eso y con
el resultado conocido de los sets; los puntos sin responder se rellenan con lo que mejor encaja (cuando
cambia el sacador, el juego tuvo que terminar).

data/<id>/winners.json  {"<inicio del punto>": {"end": s, "winner": "A"|"B", "by": nombre, "end_type": ...}}
"""

import json

import numpy as np
import pandas as pd

from padel import review
from padel.config import MatchDir
from padel.scoring.engine import RallyObs, decode_match, initial
from padel.stats import Point

END_TYPES = ("winner", "error", "smash", "doble_falta")
P_HALF = 0.95          # acierto del lado de saque (mitad derecha/izquierda) cuando el sacador está claro
HALF_MIN = 0.15        # m desde la línea central para fiarse de la mitad


def load(md: MatchDir) -> dict:
    p = md / "winners.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save(md: MatchDir, data: dict) -> None:
    tmp = (md / "winners.json").with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    tmp.replace(md / "winners.json")


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0)) / max(1e-6, min(a1 - a0, b1 - b0))


def answers(md: MatchDir, segs: list[tuple[float, float]]) -> list[dict | None]:
    """Respuesta de cada punto: la suya en winners.json, o la de un punto etiquetado a mano (labels.json)
    que se solape con él (así lo ya etiquetado no hay que repetirlo)."""
    W = load(md)
    rows = [{**v, "start": float(k)} for k, v in W.items()]
    labels = md / "labels.json"
    old = json.loads(labels.read_text())["rallies"] if labels.exists() else []
    old = [r for r in old if r.get("winner") in ("A", "B")]
    out = []
    for a, b in segs:
        k = f"{a:.2f}"
        if k in W:
            out.append({**W[k], "start": a})
            continue
        m = next((r for r in rows if _overlap(a, b, r["start"], r.get("end", r["start"] + 1)) > 0.5), None)
        if m is None:
            m = next((dict(r, src="etiquetas") for r in old if _overlap(a, b, r["start"], r["end"]) > 0.5), None)
        out.append(m)
    return out


def observations(md: MatchDir, segs: list[tuple[float, float]]) -> list[dict]:
    """Lado y mitad de saque de cada punto, mirando a los jugadores justo antes del primer golpe."""
    from padel.events.serve import serve_side, server_x

    players = pd.read_parquet(md / "players.parquet")
    hits = pd.read_parquet(md / "audio_hits.parquet").t.to_numpy()
    out = []
    for a, b in segs:
        h = hits[(hits >= a - 0.3) & (hits <= a + 2.0)]
        ts = float(h[0]) if len(h) else a + 0.5
        p_near = serve_side(players, ts + 0.15).p_near
        near = p_near >= 0.5
        x = server_x(players, ts + 0.15, near)
        even = None if np.isnan(x) or abs(x - 5) < HALF_MIN else bool((x > 5) == near)
        out.append({"p_near": float(p_near), "even": even, "t_serve": ts})
    return out


SURE_SIDE = 0.4          # |P(saca el de cerca) − 0,5| para fiarse del lado del primer saque


def _end_score(known: list[tuple[int, int]] | None):
    """Penaliza cada set terminado que no coincida con el resultado conocido (el vídeo puede no tener
    todos los sets, así que los que no se ven no cuentan)."""
    if not known:
        return None
    known = [tuple(s) for s in known]
    return lambda s: -30.0 * sum(1 for i, st in enumerate(s.sets) if i >= len(known) or st != known[i])


def score_match(md: MatchDir, beam: int = 128) -> dict:
    match = md.match
    segs = review.apply(md)
    ans = answers(md, segs)
    obs_v = observations(md, segs) if segs else []
    # propuesta del modelo de ganador (si ya hay bola seguida y bastantes puntos respondidos)
    from padel.events import winner as wm

    pts = [{"key": f"{a:.2f}", "start": a, "end": b, "t_serve": o["t_serve"], "serve_near": o["p_near"] >= 0.5}
           for (a, b), o in zip(segs, obs_v)]
    feats = wm.feature_table(md, pts) if (md / "ball" / "points").exists() else None
    p_model = wm.predict(md, feats) if feats is not None and len(feats) else {}
    obs = []
    for (a, b), o, an in zip(segs, obs_v, ans):
        pn = min(max(o["p_near"], 0.03), 0.97)
        pe = None if o["even"] is None else (P_HALF if o["even"] else 1 - P_HALF)
        w = an.get("winner") if an else None
        pm = p_model.get(f"{a:.2f}")
        obs.append(RallyObs(p_server_near=pn, p_even=pe, fixed_winner=w if w in ("A", "B") else None,
                            p_real=0.999 if w else 0.97,
                            p_near_wins=None if pm is None else min(max(pm, 0.1), 0.9)))
    end = _end_score(match.known_result)
    firsts = [match.first_server_team] if match.first_server_team else ["A", "B"]
    best = None
    for first in firsts:
        # en qué lado empieza la pareja A: si se sabe quién saca primero y el primer saque se ve claro, sale
        # de ahí (si no, lo que mejor encaje con todo; sin respuestas aún, el resultado de los sets tira
        # demasiado y acaba poniendo a cada pareja en el lado que no es)
        sides = (True, False)
        if match.first_server_team and obs_v and abs(obs_v[0]["p_near"] - 0.5) > SURE_SIDE:
            sides = ((obs_v[0]["p_near"] > 0.5) == (first == "A"),)
        for a_near in sides:
            start = initial(match.rules, first)
            try:
                lp, path = decode_match(obs, start, end, beam=beam, a_near=a_near)
            except ValueError:
                continue
            if best is None or lp > best[0]:
                best = (lp, path, first, a_near)
    if best is None:
        raise ValueError("ninguna secuencia de marcador encaja con las respuestas")
    _, path, first, a_near = best
    rows = []
    for (a, b), d, an, o, ob in zip(segs, path, ans, obs_v, obs):
        rows.append({"start": round(a, 2), "end": round(b, 2), "key": f"{a:.2f}",
                     "winner": d.winner, "status": d.status, "before": str(d.before), "after": str(d.after),
                     "server": d.before.server_team, "serve_near": o["p_near"] >= 0.5, "t_serve": o["t_serve"],
                     "a_near": a_near != d.before.sides_swapped, "set": d.before.set_index,
                     "p_near_wins": ob.p_near_wins,
                     "answer": an, "_d": d})
    for r in rows:      # confianza del modelo en el ganador que se propone (el que mejor encaja con todo)
        p = r["p_near_wins"]
        r["confidence"] = None if p is None or not r["winner"] else (p if (r["winner"] == "A") == r["a_near"] else 1 - p)
    if feats is not None and len(feats):  # lo respondido sirve para entrenar (también a los demás partidos)
        wm.save_training(md, feats, {r["key"]: (r["answer"]["winner"] == "A") == r["a_near"] for r in rows
                                     if (r["answer"] or {}).get("winner") in ("A", "B")})
    from padel.perception import identity

    ident = identity.analyse(md, rows)
    return {"points": rows, "first_server": first, "a_near": a_near, "identity": ident,
            "missing": sum(1 for r in rows if not (r["answer"] or {}).get("winner")),
            "final": str(path[-1].after) if path else str(initial(match.rules, first))}


def filled_match(res: dict, match):
    """El partido con lo que el usuario no rellenó (quién saca primero y quién juega de derecha en cada set)
    tomado de lo que se ha reconocido por la ropa. Lo que puso el usuario manda."""
    sets = (res.get("identity") or {}).get("sets", {})
    n = max([len(match.first_servers_by_set), len(match.drive_by_set)] + [s + 1 for s in sets])
    first, drive = [], []
    for s in range(n):
        auto_f = {t: v["first"] for t, v in sets.get(s, {}).items() if v.get("first")}
        auto_d = {t: v["drive"] for t, v in sets.get(s, {}).items() if v.get("drive")}
        first.append({**auto_f, **(match.first_servers_by_set[s] if s < len(match.first_servers_by_set) else {})})
        drive.append({**auto_d, **(match.drive_by_set[s] if s < len(match.drive_by_set) else {})})
    return match.model_copy(update={"first_servers_by_set": first, "drive_by_set": drive,
                                    "drive": drive[0] if drive else match.drive})


def _server_names(res: dict, match) -> list[str | None]:
    """Quién saca cada punto: en cada set, cada pareja alterna sus dos sacadores juego a juego empezando
    por el que dijo el usuario (pestaña Partido). En el tie-break no se sabe (va cambiando)."""
    out, seen = [], {}
    for r in res["points"]:
        b = r["_d"].before
        first = filled_match(res, match).first_servers_by_set
        first = first[b.set_index] if b.set_index < len(first) else {}
        team = b.server_team
        name = first.get(team)
        if name not in match.teams.get(team, []) or b.tiebreak:
            out.append(None)
            continue
        games = seen.setdefault((b.set_index, team), [])
        if b.games not in games:
            games.append(b.games)
        n = games.index(b.games)               # cuántos juegos al saque lleva esta pareja en el set
        partner = next(x for x in match.teams[team] if x != name)
        out.append(name if n % 2 == 0 else partner)
    return out


def stats_points(res: dict, match) -> list[Point]:
    """Los puntos decodificados como `stats.Point` (para las estadísticas y el vídeo con marcador)."""
    teams = match.teams
    out = []
    for r, server in zip(res["points"], _server_names(res, match)):
        d, an = r["_d"], r["answer"] or {}
        if d.status == "falso":
            continue
        winner = d.winner or an.get("winner")
        if winner not in ("A", "B"):
            continue
        by, how = an.get("by"), an.get("end_type")
        if by and not how:         # solo se dijo quién lo terminó: si es de la pareja que gana, winner; si no, error
            how = "winner" if by in teams.get(winner, []) else "error"
        out.append(Point(r["start"], r["end"], winner, server, how, by, False, d.before, d.after, d.status))
    return out


def public(res: dict) -> dict:
    """Lo que se manda a la web (sin los objetos internos)."""
    ident = res.get("identity")
    if ident:
        ident = {**ident, "sets": {s: {t: {k: v for k, v in i.items() if k != "means"} for t, i in d.items()}
                                   for s, d in ident["sets"].items()}}
    return {**res, "identity": ident, "points": [{k: v for k, v in r.items() if k != "_d"} for r in res["points"]]}

