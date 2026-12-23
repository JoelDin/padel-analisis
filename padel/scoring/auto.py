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
import logging
import os
import threading
from collections import OrderedDict

import numpy as np
import pandas as pd

from padel import review
from padel.config import MatchDir, write_atomic
from padel.review import overlap
from padel.scoring.engine import RallyObs, decode_match, initial, other
from padel.stats import Point

log = logging.getLogger(__name__)
END_TYPES = ("winner", "error", "smash", "doble_falta")
P_HALF = 0.95          # acierto del lado de saque (mitad derecha/izquierda) cuando el sacador está claro
HALF_MIN = 0.15        # m desde la línea central para fiarse de la mitad
P_SERVER = 0.98        # fiabilidad de la pareja que saca cuando lo dice el usuario
SAME_END_S = 1.0       # dos finales a menos de esto son el mismo
TRAIN_EVERY = 5        # respuestas nuevas que se juntan antes de volver a entrenar la propuesta de ganador


def load(md: MatchDir) -> dict:
    p = md / "winners.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save(md: MatchDir, data: dict) -> None:
    write_atomic(md / "winners.json", json.dumps(data, indent=1, ensure_ascii=False))


def _rows(W: dict) -> list[dict]:
    """Las respuestas con su tramo; `end` None si no se apuntó dónde acababa el punto."""
    out = []
    for k, v in W.items():
        try:
            a = float(k)
        except ValueError:
            continue
        if isinstance(v, dict):
            b = v.get("end")
            out.append({"key": k, "start": a, "end": b if isinstance(b, (int, float)) and b > a else None, "v": v})
    return out


def _assign(md: MatchDir, segs: list[tuple[float, float]], W: dict) -> tuple[list[tuple[str | None, dict | None]], list[dict]]:
    """[(clave en winners.json | None, respuesta | None)] de cada punto, y las que no son de ningún punto.

    Cada respuesta es de un solo punto. Si se partió un punto ya respondido, la respuesta va al trozo que
    acaba donde acababa él (quién ganó se ve al final), aunque la clave (el inicio) sea la del primero."""
    keys = [f"{a:.2f}" for a, _ in segs]
    rows = _rows(W)
    out: list = [(None, None)] * len(segs)
    exact = {k: i for i, k in enumerate(keys)}
    loose = []
    for r in rows:
        i = exact.get(r["key"])
        if i is None:
            loose.append(r)
            continue
        if r["end"] is not None and abs(segs[i][1] - r["end"]) > SAME_END_S:
            j = next((j for j, (a, b) in enumerate(segs) if a > segs[i][0] and a < r["end"]
                      and abs(b - r["end"]) <= SAME_END_S and keys[j] not in W), None)
            if j is not None:
                i = j
        out[i] = (r["key"], {**r["v"], "start": segs[i][0]})
    pairs, orphans = [], []
    for r in loose:
        a, b = r["start"], r["end"] or r["start"] + 1.0
        found = []
        for i, (c, d) in enumerate(segs):
            inter, iou = overlap(a, b, c, d)
            if inter > 0.5 * min(b - a, d - c):
                found.append((abs(d - b) <= SAME_END_S, iou, i))
        if found:
            pairs.append((*max(found), r))
        else:
            orphans.append(r)
    for _, _, i, r in sorted(pairs, key=lambda x: x[:3], reverse=True):
        if out[i][1] is None:                       # si no, ya hay una más nueva de ese punto
            out[i] = (r["key"], {**r["v"], "start": r["start"]})
    return out, orphans


def _labelled(md: MatchDir) -> list[dict]:
    p = md / "labels.json"
    old = json.loads(p.read_text()).get("rallies", []) if p.exists() else []
    return [r for r in old if r.get("winner") in ("A", "B")]


def _answers(md: MatchDir, segs) -> tuple[list[dict | None], list[dict]]:
    got, orphans = _assign(md, segs, load(md))
    out = [a for _, a in got]
    pairs = []
    for r in _labelled(md):
        a, b = r["start"], r.get("end") or r["start"] + 1.0
        for i, (c, d) in enumerate(segs):
            inter, iou = overlap(a, b, c, d)
            if out[i] is None and inter > 0.5 * min(b - a, d - c):
                pairs.append((iou, i, r))
    used = set()
    for _, i, r in sorted(pairs, key=lambda x: -x[0]):
        if out[i] is None and id(r) not in used:
            used.add(id(r))
            out[i] = dict(r, src="etiquetas")
    return out, orphans


def answers(md: MatchDir, segs: list[tuple[float, float]]) -> list[dict | None]:
    """Respuesta de cada punto: la suya en winners.json, o la de un punto etiquetado a mano (labels.json)
    que se solape con él (así lo ya etiquetado no hay que repetirlo)."""
    return _answers(md, segs)[0]


def put(md: MatchDir, key: str, body: dict | None) -> None:
    """Guarda lo que se dice de un punto (se mezcla con lo que ya hubiera) o lo borra (None). Las respuestas de
    antes de mover, partir o volver a detectar los puntos se pasan a la clave de ahora, para no pisar ninguna."""
    segs, W = review.apply(md), load(md)
    keys = [f"{a:.2f}" for a, _ in segs]
    got, _ = _assign(md, segs, W)
    moved = [(k, keys[i]) for i, (k, _) in enumerate(got) if k is not None and k != keys[i]]
    vals = {k: W.pop(k) for k, _ in moved}
    W.update({new: vals[old] for old, new in moved})
    if body is not None:
        W[key] = {k: v for k, v in {**W.get(key, {}), **body}.items() if v is not None}
        W[key].pop("borrada", None)
    else:
        W.pop(key, None)
        if key in keys and (_answers_without(md, segs, W)[keys.index(key)] or {}).get("src"):
            W[key] = {"borrada": True, "end": round(segs[keys.index(key)][1], 2)}    # tapa lo etiquetado a mano
    save(md, W)


def _answers_without(md: MatchDir, segs, W: dict) -> list[dict | None]:
    got = [a for _, a in _assign(md, segs, W)[0]]
    for i, (c, d) in enumerate(segs):
        if got[i] is None and any(overlap(r["start"], r.get("end") or r["start"] + 1.0, c, d)[0] > 0 for r in _labelled(md)):
            got[i] = {"src": "etiquetas"}
    return got


# ── lo que se ha leído o calculado ya (hasta que cambie el fichero) ─
def _sig(p) -> tuple | None:
    try:
        st = os.stat(p)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


class _Lru:
    """Los últimos `n` valores, cada uno con la firma de los ficheros de los que sale."""

    def __init__(self, n: int):
        self.n, self.d, self.lock = n, OrderedDict(), threading.Lock()

    def get(self, key, sig):
        with self.lock:
            v = self.d.get(key)
            if v is None or v[0] != sig:
                return None
            self.d.move_to_end(key)
            return v[1]

    def put(self, key, sig, value):
        with self.lock:
            self.d[key] = (sig, value)
            self.d.move_to_end(key)
            while len(self.d) > self.n:
                self.d.popitem(last=False)
        return value


_obs_cache, _frames, _results, _idents = _Lru(4), _Lru(1), _Lru(8), _Lru(8)


def _light(md: MatchDir, sig) -> tuple[pd.DataFrame | None, np.ndarray]:
    """Lo justo para mirar los saques: posiciones de los jugadores (ordenadas por tiempo) y golpes."""
    got = _frames.get(str(md.root), sig)
    if got is None:
        players = None
        if (md / "players.parquet").exists():
            players = pd.read_parquet(md / "players.parquet", columns=["t", "cx", "cy", "conf"])
            players = players.sort_values("t", kind="stable", ignore_index=True)
        hits = pd.read_parquet(md / "audio_hits.parquet").t.to_numpy() if (md / "audio_hits.parquet").exists() \
            else np.array([])
        got = _frames.put(str(md.root), sig, (players, np.sort(hits)))
    return got


def observations(md: MatchDir, segs: list[tuple[float, float]]) -> list[dict]:
    """Lado y mitad de saque de cada punto, mirando a los jugadores justo antes del primer golpe. Sin
    jugadores detectados no se sabe nada de los saques (y el marcador sale solo de las respuestas)."""
    from padel.events.serve import serve_side, server_x

    sig = (_sig(md / "players.parquet"), _sig(md / "audio_hits.parquet"))
    done = _obs_cache.get(str(md.root), sig)
    if done is None:
        done = _obs_cache.put(str(md.root), sig, {})
    out = []
    for a, _ in segs:
        k = round(a, 3)
        if k not in done:
            players, hits = _light(md, sig)
            h = hits[np.searchsorted(hits, a - 0.3):np.searchsorted(hits, a + 2.0, "right")]
            ts = float(h[0]) if len(h) else a + 0.5
            p_near, even = 0.5, None
            if players is not None:
                t = players.t.to_numpy()
                w = players.iloc[np.searchsorted(t, ts - 3.0):np.searchsorted(t, ts + 3.0, "right")]
                p_near = float(serve_side(w, ts + 0.15).p_near)
                x = server_x(w, ts + 0.15, p_near >= 0.5)
                even = None if np.isnan(x) or abs(x - 5) < HALF_MIN else bool((x > 5) == (p_near >= 0.5))
            done[k] = {"p_near": p_near, "even": even, "t_serve": ts}
        out.append(dict(done[k]))
    return out


SURE_SIDE = 0.4          # |P(saca el de cerca) − 0,5| para fiarse del lado del primer saque


def _set_range(match, t: float) -> tuple[int, int | None] | None:
    """(primer, último) set en que puede estar un punto que empieza en t, según los tiempos de los sets."""
    lo, hi = 0, None
    for k, (s, e) in enumerate(match.set_times):
        if s is not None:
            if t >= s - 1.0:
                lo = max(lo, k)
            elif k:
                hi = k - 1 if hi is None else min(hi, k - 1)
        if e is not None:
            if t > e + 1.0:
                lo = max(lo, k + 1)
            else:
                hi = k if hi is None else min(hi, k)
    lo = min(lo, 2 * match.rules.sets_to_win - 2)
    return None if hi is not None and hi < lo else (lo, hi)


def _complete(match) -> bool:
    """¿Llega el vídeo hasta el final del partido? (se marcó cuándo acaba el último set del resultado)"""
    n = len(match.known_result or [])
    return bool(n) and len(match.set_times) >= n and match.set_times[n - 1][1] is not None


def _signature(md: MatchDir) -> tuple:
    names = ("match.json", "points.json", "review.json", "winners.json", "labels.json", "players.parquet",
             "audio_hits.parquet", "court.json", "ball/points", "identity/crops.parquet", "identity/names.json")
    return tuple(_sig(md / f) for f in names)


def _derived(md: MatchDir) -> tuple:
    """Lo que el propio cálculo puede escribir: las pistas de la bola y con qué se entrena (de todos los partidos)."""
    return _sig(md / "winner_feats.parquet"), tuple((m.id, _sig(m / "winner_train.parquet")) for m in MatchDir.all())


def score_match(md: MatchDir, beam: int = 256) -> dict:
    """El marcador con lo que se sabe ahora mismo. Si no ha cambiado ningún fichero se devuelve lo ya calculado."""
    sig = _signature(md)
    res = _results.get((str(md.root), beam), (sig, _derived(md)))
    if res is None:
        res = _score_match(md, beam)
        _results.put((str(md.root), beam), (sig, _derived(md)), res)
    return {**res, "points": [dict(r) for r in res["points"]]}


def _propose(md: MatchDir, segs, obs_v) -> tuple[pd.DataFrame | None, dict[str, float]]:
    """Propuesta del modelo de ganador (si ya hay bola seguida y bastantes puntos respondidos). Es una ayuda:
    si falla, el marcador se calcula sin ella."""
    if not segs or not (md / "ball" / "points").exists():
        return None, {}
    try:
        from padel.events import winner as wm

        pts = [{"key": f"{a:.2f}", "start": a, "end": b, "t_serve": o["t_serve"], "serve_near": o["p_near"] >= 0.5}
               for (a, b), o in zip(segs, obs_v)]
        feats = wm.feature_table(md, pts)
        return feats, wm.predict(md, feats) if feats is not None and len(feats) else {}
    except Exception:
        log.exception("no se ha podido proponer quién ganó los puntos")
        return None, {}


def _keep_training(md: MatchDir, feats: pd.DataFrame | None, near_won: dict[str, bool], done: bool) -> None:
    """Guarda lo respondido para entrenar (también a los demás partidos), solo si cambia y no a cada respuesta:
    cada cambio obliga a entrenar otra vez. Si no se puede escribir, el marcador sale igual."""
    if feats is None or not len(feats):
        return
    try:
        from padel.events import winner as wm

        p = md / "winner_train.parquet"
        have = {}
        if p.exists():
            t = pd.read_parquet(p, columns=["near_won"]).near_won
            have = {k.split("/", 1)[1]: bool(v) for k, v in t.items()}
        want = {k: v for k, v in near_won.items() if k in feats.index}
        changed = len(set(have.items()) ^ set(want.items()))
        if changed and (done or changed >= TRAIN_EVERY or not p.exists()):
            wm.save_training(md, feats, want)
    except Exception:
        log.exception("no se ha podido guardar lo respondido para entrenar")


def _identity(md: MatchDir, rows: list[dict]) -> dict | None:
    """Quién es quién (solo se recalcula si cambian las fotos, los nombres o los turnos de saque)."""
    from padel.perception import identity

    turns = tuple((r["key"], r["status"] == "falso", r["a_near"], r["_d"].before.set_index, r["_d"].before.server_team,
                   r["_d"].before.games, r["_d"].before.tiebreak) for r in rows)
    sig = (_sig(md / "identity" / "crops.parquet"), _sig(md / "identity" / "names.json"), turns)
    got = _idents.get(str(md.root), sig)
    if got is None:
        try:
            got = (identity.analyse(md, rows) if rows else None,)
        except Exception:
            log.exception("no se ha podido reconocer a los jugadores")
            return None
        _idents.put(str(md.root), sig, got)
    return got[0]


def _known_server(an: dict | None, teams: dict) -> str | None:
    """Pareja que sacaba, si lo dice la respuesta: el sacador etiquetado a mano o una doble falta."""
    if not an:
        return None
    if an.get("end_type") == "doble_falta" and an.get("winner") in ("A", "B"):
        return other(an["winner"])
    own = [t for t in ("A", "B") if an.get("server") in teams.get(t, [])]
    return own[0] if len(own) == 1 else None


def _score_match(md: MatchDir, beam: int) -> dict:
    match = md.match
    segs = review.apply(md)
    ans, orphans = _answers(md, segs)
    obs_v = observations(md, segs) if segs else []
    feats, p_model = _propose(md, segs, obs_v)
    obs = []
    for (a, b), o, an in zip(segs, obs_v, ans):
        pn = None if o["p_near"] == 0.5 else min(max(o["p_near"], 0.03), 0.97)
        pe = None if o["even"] is None else (P_HALF if o["even"] else 1 - P_HALF)
        w = an.get("winner") if an else None
        w = w if w in ("A", "B") else None
        pm = p_model.get(f"{a:.2f}")
        srv = _known_server(an, match.teams)
        obs.append(RallyObs(p_server_near=pn, p_even=pe, fixed_winner=w, p_real=0.999 if w else 0.97,
                            p_server_a=None if srv is None else (P_SERVER if srv == "A" else 1 - P_SERVER),
                            p_near_wins=None if pm is None else min(max(pm, 0.1), 0.9),
                            set_range=_set_range(match, a)))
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
            lp, path = decode_match(obs, start, beam=beam, a_near=a_near, known=match.known_result,
                                    complete=_complete(match))
            if best is None or lp > best[0]:
                best = (lp, path, first, a_near)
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
    missing = sum(1 for r in rows if not (r["answer"] or {}).get("winner"))
    _keep_training(md, feats, {r["key"]: (r["answer"]["winner"] == "A") == r["a_near"] for r in rows
                               if (r["answer"] or {}).get("winner") in ("A", "B")}, done=not missing)
    return {"points": rows, "first_server": first, "a_near": a_near, "identity": _identity(md, rows),
            "missing": missing, "final": str(path[-1].after) if path else str(initial(match.rules, first)),
            "orphans": [{"key": r["key"], "start": r["start"], "end": r["end"], "winner": r["v"].get("winner")}
                        for r in orphans]}


def filled_match(res: dict, match):
    """El partido con lo que el usuario no rellenó (quién saca primero y quién juega de derecha en cada set)
    tomado de lo que se ha reconocido por la ropa. Lo que puso el usuario manda."""
    sets = (res.get("identity") or {}).get("sets", {})
    n = max([len(match.first_servers_by_set), len(match.drive_by_set), 1] + [s + 1 for s in sets])
    known = lambda d: {t: n for t, n in d.items() if n in match.teams.get(t, [])}      # sin nombres que ya no están
    of = lambda rows, s: known(rows[s]) if s < len(rows) else {}
    first, drive = [], []
    for s in range(n):
        auto_f = known({t: v["first"] for t, v in sets.get(s, {}).items()})
        auto_d = known({t: v["drive"] for t, v in sets.get(s, {}).items()})
        first.append({**auto_f, **of(match.first_servers_by_set, s)})
        drive.append({**known(match.drive), **auto_d, **of(match.drive_by_set, s)})
    return match.model_copy(update={"first_servers_by_set": first, "drive_by_set": drive, "drive": drive[0]})


def _partner(match, team: str, name: str) -> str | None:
    return next((x for x in match.teams[team] if x != name), None)


def _server_names(res: dict, match) -> list[str | None]:
    """Quién saca cada punto: en cada set, cada pareja alterna sus dos sacadores juego a juego empezando
    por el que dijo el usuario (pestaña Partido). El tie-break sigue los mismos turnos: por eso basta con el
    turno (0–3) que lleva la cuenta del marcador y con cuál era el primero del set."""
    out, first_by_set, last = [], filled_match(res, match).first_servers_by_set, None
    for r in res["points"]:
        b = r["_d"].before
        if r["_d"].status == "sobra":          # siguen con el juego de antes: saca el mismo
            out.append(last)
            continue
        first = first_by_set[b.set_index] if b.set_index < len(first_by_set) else {}
        name = first.get(b.server_team)
        turn0 = ((b.tb_first_server if b.tiebreak else b.server) - sum(b.games)) % 4       # el del primer juego del set
        if b.rotation[turn0][0] != b.server_team:
            turn0 += 1
        if name in match.teams.get(b.server_team, []):
            last = name if b.server == turn0 % 4 else _partner(match, b.server_team, name)
        else:
            last = None
        out.append(last)
    return out


def stats_points(res: dict, match) -> list[Point]:
    """Los puntos decodificados como `stats.Point` (para las estadísticas y el vídeo con marcador)."""
    out = []
    for r, server in zip(res["points"], _server_names(res, match)):
        d, an = r["_d"], r["answer"] or {}
        if d.status == "falso":
            continue
        winner = d.winner or an.get("winner")
        if winner not in ("A", "B"):
            continue
        by, how = who_and_how(an.get("by"), an.get("end_type"), winner, match.teams)
        if how == "doble_falta" and by is None and server in match.teams[other(winner)]:
            by = server
        # el primer saque fallado no se apunta en «¿Quién ganó?»: solo se sabe en lo etiquetado a mano
        fault = bool(an.get("first_serve_fault")) if an.get("src") == "etiquetas" else None
        out.append(Point(r["start"], r["end"], winner, server, how, by, fault, d.before, d.after, d.status))
    return out


def who_and_how(by: str | None, how: str | None, winner: str, teams: dict) -> tuple[str | None, str | None]:
    """Quién terminó el punto y cómo, sin contradicciones: un winner es de la pareja que gana y un error, de la
    que pierde. Si solo se dijo quién, el cómo sale de ahí; si no cuadran, manda quién (y quién ganó)."""
    mine, theirs = by in teams.get(winner, []), by in teams.get(other(winner), [])
    if mine == theirs:                     # no se dijo quién (o es un nombre que ya no está, o repetido)
        return (by if mine else None), how
    if mine and how not in ("winner", "smash"):
        return by, "winner"
    if theirs and how in (None, "winner", "smash"):
        return by, "error"
    return by, how


def public(res: dict) -> dict:
    """Lo que se manda a la web (sin los objetos internos)."""
    ident = res.get("identity")
    if ident:
        ident = {**ident, "sets": {s: {t: {k: v for k, v in i.items() if k != "means"} for t, i in d.items()}
                                   for s, d in ident["sets"].items()}}
    return {**res, "identity": ident, "points": [{k: v for k, v in r.items() if k != "_d"} for r in res["points"]]}

