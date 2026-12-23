"""Estadísticas por jugador y por pareja a partir de los puntos (etiquetados a mano o detectados).

Cada punto necesita: start, end, winner (A/B), server, end_type (winner | smash | error | no_forzado |
forzado | doble_falta), by (quién lo terminó) y opcionalmente first_serve_fault (None si no se sabe).
Los puntos que "sobran" (mala cuenta) cuentan para golpes y errores, pero no para el marcador.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from padel.config import Match
from padel.scoring.engine import PlayedPoint, Score, initial, other, replay_played


@dataclass
class Point:
    start: float
    end: float
    winner: str
    server: str | None
    end_type: str | None
    by: str | None
    first_fault: bool | None         # ¿falló el primer saque? None: no se apuntó
    before: Score
    after: Score
    status: str                      # ok | sobra | cierre | sacador_raro

    @property
    def counts(self) -> bool:
        return self.status != "sobra"

    @property
    def duration(self) -> float:
        return self.end - self.start


def build_points(rallies: list[dict], match: Match) -> list[Point]:
    team_of = {n: t for t, names in match.teams.items() for n in names}
    scoring = [r for r in sorted(rallies, key=lambda r: r["start"])
               if r["start"] >= match.start_time and r.get("winner") in ("A", "B")
               and not any(a <= r["start"] < b for a, b in match.non_scoring)]
    played = replay_played(initial(match.rules, match.first_server_team or "A"),
                           [PlayedPoint(r["winner"], team_of.get(r.get("server")), bool(r.get("game_ended")))
                            for r in scoring])
    return [Point(r["start"], r.get("end") or r["start"], r["winner"], r.get("server"), r.get("end_type"),
                  r.get("by"), bool(r.get("first_serve_fault")), b, a, st)
            for r, (b, a, st) in zip(scoring, played)]


def set_label(points: list[Point]) -> str:
    """De qué son las estadísticas: «Set 1», o «Partido» si se ha jugado más de uno."""
    n = len({len(p.before.sets) for p in points})
    return "Partido" if n > 1 else f"Set {len(points[0].before.sets) + 1}" if points else "Partido"


@dataclass
class Game:
    """Un juego (o tie-break) con sus puntos."""
    points: list[Point]
    done: bool = False
    winner: str | None = None        # None si no se sabe: sin terminar, o faltan puntos por medio
    after: Score | None = None       # marcador al acabar

    @property
    def before(self) -> Score:
        return self.points[0].before

    @property
    def tiebreak(self) -> bool:
        return self.before.tiebreak

    @property
    def result(self) -> str:
        """Cómo queda la cuenta: «3-2», o «set 6-4» si con él acaba el set."""
        if not self.done:
            return "sin terminar"
        if self.after.sets != self.before.sets:
            return "set {}-{}".format(*self.after.sets[-1])
        return "{}-{}".format(*self.after.games)


def games(points: list[Point]) -> list[Game]:
    """Los juegos, en orden. Un juego acaba con su último punto o, si se dio por terminado antes de tiempo,
    con el marcador que ya trae el punto siguiente."""
    out: list[Game] = []
    counted = [p for p in points if p.counts]
    key = lambda s: (s.sets, s.games, s.tiebreak)
    for p in counted:
        if not out or key(out[-1].before) != key(p.before):
            out.append(Game([]))
        out[-1].points.append(p)
    for g, nxt in zip(out, [*out[1:], None]):
        last = g.points[-1].after
        if key(last) == key(g.before):
            if nxt is None:
                continue                                   # el último, sin terminar
            last = nxt.before
        g.done, g.after = True, last
        g.winner = _game_winner(g.before, last)
    return out


def _game_winner(before: Score, after: Score) -> str | None:
    """Quién ganó el juego que hay entre los dos marcadores; None si hay más de uno (faltan puntos)."""
    if after.sets == before.sets:
        d = (after.games[0] - before.games[0], after.games[1] - before.games[1])
        return {(1, 0): "A", (0, 1): "B"}.get(d)
    if len(after.sets) != len(before.sets) + 1:
        return None
    a, b = after.sets[-1]
    if before.super_tiebreak:
        return "A" if a > b else "B"
    d = (a - before.games[0], b - before.games[1])
    return {(1, 0): "A", (0, 1): "B"}.get(d)


def unique_names(points: list[Point], match: Match) -> tuple[list[Point], Match]:
    """Si dos jugadores se llaman igual se distinguen por su pareja («Ana (A)»), que si no se sumarían juntos;
    y los nombres vacíos se completan (A1, A2…)."""
    teams = {}
    for t in ("A", "B"):
        own = [(str(n or "").strip() or f"{t}{i + 1}") for i, n in enumerate(match.teams.get(t, []))]
        teams[t] = own + [f"{t}{i + 1}" for i in range(len(own), 2)]
    every = teams["A"] + teams["B"]
    if len(set(every)) == len(every):
        return points, match if teams == match.teams else match.model_copy(update={"teams": teams})
    new = {}
    for t in ("A", "B"):
        new[t] = []
        for i, n in enumerate(teams[t]):
            same = "" if teams[t].count(n) == 1 else f" {teams[t][:i + 1].count(n)}"
            new[t].append(n if every.count(n) == 1 else f"{n}{same} ({t})")

    def of(name, team):
        t = next((t for t in (team, other(team)) if name in teams[t]), None)
        return new[t][teams[t].index(name)] if t else name

    def named(d):
        return {t: of(n, t) for t, n in d.items()}
    pts = [replace(p, server=of(p.server, p.before.server_team),
                   by=of(p.by, p.winner if KIND.get(p.end_type, p.end_type) == "winner" else other(p.winner)))
           for p in points]
    return pts, match.model_copy(update={
        "teams": new, "drive": named(match.drive), "drive_by_set": [named(d) for d in match.drive_by_set],
        "first_servers_by_set": [named(d) for d in match.first_servers_by_set]})


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}% ({a}/{b})" if b else "-"


def _key_point(p: Point) -> str | None:
    """'break' si el resto gana el juego con este punto, 'juego' si lo gana el sacador."""
    if p.before.tiebreak or not p.counts:
        return None
    t = p.before.game_point_for()
    if t is None:
        return None
    return "juego" if t == p.before.server_team else "break"


def receiver(p: Point, match: Match) -> str | None:
    """Quién resta: el saque va en diagonal, así que con el marcador par (0-0, 15-15, 40-40…) resta
    el de drive y con el impar el de revés. En el tie-break, igual con los puntos del tie-break."""
    team_of = {n: t for t, names in match.teams.items() for n in names}
    rec_team = other(team_of.get(p.server, p.before.server_team))
    by_set = match.drive_by_set[p.before.set_index] if p.before.set_index < len(match.drive_by_set) else {}
    drive = by_set.get(rec_team) or match.drive.get(rec_team)
    if drive not in match.teams[rec_team]:
        return None
    reves = next((n for n in match.teams[rec_team] if n != drive), None)
    return drive if sum(p.before.points) % 2 == 0 else reves


# en la pestaña «¿Quién ganó?» se apunta solo winner / error / smash / doble falta: el smash es un winner
# (y se cuenta aparte) y el error, sin distinguir forzado o no, va con los errores
KIND = {"smash": "winner", "error": "no_forzado"}
KINDS = ("winner", "no_forzado", "forzado", "doble_falta")


def compute(points: list[Point], match: Match) -> dict:
    """Los recuentos por jugador («players») y por pareja («teams»). `match` sale con los nombres con los que
    se cuenta (los mismos, salvo que haya repetidos)."""
    points, match = unique_names(points, match)
    team_of = {n: t for t, names in match.teams.items() for n in names}
    players = [n for t in ("A", "B") for n in match.teams[t]]
    P = {n: Counter() for n in players}
    T = {t: Counter() for t in ("A", "B")}
    dur = defaultdict(list)

    for p in points:
        kind = KIND.get(p.end_type, p.end_type)
        if p.by in P:
            if kind:
                P[p.by][kind] += 1
            P[p.by]["smash"] += p.end_type == "smash"
            if kind in ("no_forzado", "forzado"):
                P[p.by]["errores"] += 1
                if _key_point(p):
                    P[p.by]["errores_clave"] += 1
            dur[p.by].append(p.duration)
            kp = _key_point(p)
            if kp and kind:
                P[p.by][f"{kind}_clave"] += 1
            if p.duration >= 15 and kind:
                P[p.by][f"{kind}_largo"] += 1
        if kind == "forzado":           # error forzado: lo provoca la pareja contraria
            T[p.winner]["forzados_provocados"] += 1
        if not p.counts:
            T[p.winner]["sobra"] += 1
            continue
        T[p.winner]["puntos"] += 1
        T[p.winner][f"por_{kind}" if kind in KINDS else "por_sin_apuntar"] += 1
        srv_team = team_of.get(p.server, p.before.server_team)
        T[srv_team]["puntos_saque"] += 1
        T[other(srv_team)]["puntos_resto"] += 1
        T[p.winner]["ganados_saque" if p.winner == srv_team else "ganados_resto"] += 1
        if p.before.tiebreak:
            T[p.winner]["tb_puntos"] += 1
        kp = _key_point(p)
        if kp == "break":
            T[other(srv_team)]["bolas_break"] += 1
            T[srv_team]["bolas_break_contra"] += 1
            if p.winner == srv_team:
                T[srv_team]["break_salvadas"] += 1
        rec = receiver(p, match)
        if rec in P:
            r = P[rec]
            r["resto_puntos"] += 1
            r["resto_ganados"] += p.winner != srv_team
            if p.first_fault is not None:
                n = "2o" if p.first_fault else "1o"
                r[f"resto_vs_{n}"] += 1
                r[f"resto_vs_{n}_ganados"] += p.winner != srv_team
        if p.server in P:
            s = P[p.server]
            s["saque_puntos"] += 1
            s["saque_ganados"] += p.winner == srv_team
            if p.first_fault is not None:
                s["saque_visto"] += 1              # se sabe si entró el primer saque
                s["primer_fallado"] += p.first_fault
                s["segundo_ganados" if p.first_fault else "primero_ganados"] += p.winner == srv_team

    # juegos al saque (los tie-breaks no son de nadie)
    all_games = games(points)
    for g in all_games:
        if g.tiebreak or g.winner is None:
            continue
        server = g.points[0].server
        srv_team = team_of.get(server, g.before.server_team)
        if server in P:
            P[server]["juegos_saque"] += 1
            P[server]["juegos_saque_ganados"] += g.winner == srv_team
        T[srv_team]["juegos_saque"] += 1
        T[srv_team]["juegos_saque_ganados"] += g.winner == srv_team
        T[other(srv_team)]["breaks"] += g.winner != srv_team   # incluye juegos cerrados por mala cuenta

    # racha máxima de puntos seguidos
    run, prev = 0, None
    for p in points:
        if not p.counts:
            continue
        run = run + 1 if p.winner == prev else 1
        prev = p.winner
        T[p.winner]["racha"] = max(T[p.winner]["racha"], run)

    return {"players": P, "teams": T, "dur": dur, "points": points, "games": all_games, "match": match}


def render_txt(res: dict, match: Match, title: str) -> str:
    P, T, points, match = res["players"], res["teams"], res["points"], res["match"]
    players = [n for t in ("A", "B") for n in match.teams[t]]
    names = {t: "-".join(match.teams[t]) for t in ("A", "B")}
    counted = [p for p in points if p.counts]
    final = points[-1].after if points else None
    W = max(14, 2 + max(len(n) for n in [*players, *names.values()]))
    faults = any(P[n]["saque_visto"] for n in players)       # ¿se sabe algo de los primeros saques?
    out = []
    line = lambda label, vals: out.append(f"  {label:<34}" + "".join(f"{v:>{W}}" for v in vals))

    out += [title, "=" * len(title), ""]
    if final:
        out.append(f"Marcador: {names['A']} vs {names['B']}  →  {final}")
    out.append(f"Puntos jugados: {len(points)} (cuentan {len(counted)}, sobran {len(points) - len(counted)} por mala cuenta)")
    durs = [p.duration for p in counted]
    if durs:
        out.append(f"Duración media del punto: {sum(durs) / len(durs):.1f} s · el más largo {max(durs):.1f} s")
    out.append("")

    # ── jugadores ───────────────────────────────────────────────────
    out.append("JUGADORES")
    out.append("  " + " " * 34 + "".join(f"{n:>{W}}" for n in players))
    out.append("  " + " " * 34 + "".join(f"{'(' + t + ')':>{W}}" for t in ("A", "B") for _ in match.teams[t]))
    g = lambda k: [P[n][k] for n in players]
    out.append("  Cómo terminan los puntos")
    line("Winners", g("winner"))
    line("  de ellos, smash", g("smash"))
    line("Errores", g("errores"))
    line("Dobles faltas", g("doble_falta"))
    line("Balance (winners - errores - DF)", [P[n]["winner"] - P[n]["errores"] - P[n]["doble_falta"] for n in players])
    line("Errores en bolas de juego/break", g("errores_clave"))
    line("Winners en bolas de juego/break", g("winner_clave"))
    out.append("")
    out.append("  Saque")
    line("Juegos al saque ganados", [f"{P[n]['juegos_saque_ganados']}/{P[n]['juegos_saque']}" for n in players])
    line("Puntos al saque ganados", [_pct(P[n]["saque_ganados"], P[n]["saque_puntos"]).split(" ")[0] for n in players])
    line("  (ganados/jugados)", [f"{P[n]['saque_ganados']}/{P[n]['saque_puntos']}" for n in players])
    if faults:
        line("Primeros saques dentro", [_pct(P[n]["saque_visto"] - P[n]["primer_fallado"], P[n]["saque_visto"]) for n in players])
        line("Puntos ganados con 1er saque", [_pct(P[n]["primero_ganados"], P[n]["saque_visto"] - P[n]["primer_fallado"]) for n in players])
        line("Puntos ganados con 2º saque", [_pct(P[n]["segundo_ganados"], P[n]["primer_fallado"]) for n in players])
    out.append("")
    out.append("  Resto")
    line("Puntos al resto ganados", [_pct(P[n]["resto_ganados"], P[n]["resto_puntos"]).split(" ")[0] for n in players])
    line("  (ganados/jugados)", [f"{P[n]['resto_ganados']}/{P[n]['resto_puntos']}" for n in players])
    if faults:
        line("Ganados al resto vs 1er saque", [_pct(P[n]["resto_vs_1o_ganados"], P[n]["resto_vs_1o"]) for n in players])
        line("Ganados al resto vs 2º saque", [_pct(P[n]["resto_vs_2o_ganados"], P[n]["resto_vs_2o"]) for n in players])
    out.append("")

    # ── parejas ─────────────────────────────────────────────────────
    out.append("PAREJAS")
    out.append("  " + " " * 34 + "".join(f"{names[t]:>{W}}" for t in ("A", "B")))
    t = lambda k: [T["A"][k], T["B"][k]]
    line("Puntos ganados", [_pct(T[x]["puntos"], len(counted)).split(" ")[0] + f" ({T[x]['puntos']})" for x in ("A", "B")])
    line("  por winner propio", t("por_winner"))
    line("  por error del rival", [T[x]["por_no_forzado"] + T[x]["por_forzado"] for x in ("A", "B")])
    line("  por doble falta del rival", t("por_doble_falta"))
    if any(t("por_sin_apuntar")):
        line("  sin apuntar cómo", t("por_sin_apuntar"))
    line("Puntos ganados al saque", [_pct(T[x]["ganados_saque"], T[x]["puntos_saque"]).split(" ")[0] for x in ("A", "B")])
    line("Puntos ganados al resto", [_pct(T[x]["ganados_resto"], T[x]["puntos_resto"]).split(" ")[0] for x in ("A", "B")])
    line("Juegos al saque ganados", [f"{T[x]['juegos_saque_ganados']}/{T[x]['juegos_saque']}" for x in ("A", "B")])
    line("Breaks hechos", t("breaks"))
    line("Bolas de break tenidas", t("bolas_break"))
    line("Bolas de break salvadas", [f"{T[x]['break_salvadas']}/{T[x]['bolas_break_contra']}" for x in ("A", "B")])
    line("Puntos en el tie-break", t("tb_puntos"))
    line("Racha máxima de puntos seguidos", t("racha"))
    out.append("")

    # ── juego a juego ───────────────────────────────────────────────
    out.append("JUEGO A JUEGO")
    n_sets, prev = len({g.before.sets for g in res["games"]}), None
    for g in res["games"]:
        if n_sets > 1 and g.before.sets != prev:
            prev = g.before.sets
            out.append(f"  Set {len(prev) + 1}")
        kind = "tie-break" if g.tiebreak else f"saca {g.points[0].server or names[g.before.server_team]}"
        seq = "".join(q.winner for q in g.points)
        g0 = "{}-{}".format(*g.before.games)
        res_txt = f"[{g.result.removeprefix('set ')}]" if g.result.startswith("set ") else g.result
        out.append(f"  {g0:>5}  {kind:<{W}} puntos {seq:<16} → {res_txt}")
    out.append("")
    out.append("Notas: los errores se apuntan al que falla (forzados y no forzados juntos); las dobles faltas van aparte.")
    out.append("Resto: con el marcador par resta el de drive y con el impar el de revés.")
    return "\n".join(out) + "\n"


# ── para la web ─────────────────────────────────────────────────────
def _frac(num: str, den: str):
    return lambda c: {"n": c[num], "d": c[den], "pct": round(100 * c[num] / c[den], 1) if c[den] else None}


# (clave, nombre, explicación, formato, función). «int» es un número; «pct» y «frac», {n, d, pct}: n de d, con
# el porcentaje ya hecho (None si d es 0): «pct» se enseña como 54% (n/d) y «frac», como n/d
PLAYER_METRICS = [
    ("winners", "Winners", "Puntos que gana directamente, smash incluidos", "int", lambda c: c["winner"]),
    ("smash", "Smash", "Winners que fueron de smash", "int", lambda c: c["smash"]),
    ("errors", "Errores", "Puntos que pierde por fallar él, forzados o no (sin dobles faltas)", "int", lambda c: c["errores"]),
    ("double_faults", "Dobles faltas", "Puntos perdidos por fallar los dos saques", "int", lambda c: c["doble_falta"]),
    ("balance", "Balance", "Winners menos errores y dobles faltas", "int",
     lambda c: c["winner"] - c["errores"] - c["doble_falta"]),
    ("winners_key", "Winners en puntos clave", "Winners en bolas de juego o de break", "int", lambda c: c["winner_clave"]),
    ("errors_key", "Errores en puntos clave", "Errores en bolas de juego o de break", "int", lambda c: c["errores_clave"]),
    ("winners_long", "Winners en puntos largos", "Winners en puntos de 15 s o más", "int", lambda c: c["winner_largo"]),
    ("errors_long", "Errores en puntos largos", "Errores en puntos de 15 s o más", "int",
     lambda c: c["no_forzado_largo"] + c["forzado_largo"]),
    ("serve_points", "Puntos ganados al saque", "De los puntos que saca él, cuántos gana su pareja", "pct",
     _frac("saque_ganados", "saque_puntos")),
    ("serve_games", "Juegos ganados al saque", "De los juegos en los que saca él, cuántos gana su pareja", "frac",
     _frac("juegos_saque_ganados", "juegos_saque")),
    ("first_in", "Primeros saques dentro", "De los puntos que saca, en cuántos entra el primer saque", "pct",
     lambda c: _frac("n", "d")({"n": c["saque_visto"] - c["primer_fallado"], "d": c["saque_visto"]})),
    ("first_won", "Ganados con el primer saque", "De los puntos en que entra su primer saque, cuántos gana su pareja",
     "pct", lambda c: _frac("n", "d")({"n": c["primero_ganados"], "d": c["saque_visto"] - c["primer_fallado"]})),
    ("second_won", "Ganados con el segundo saque", "De los puntos en que falla el primer saque, cuántos gana su pareja",
     "pct", _frac("segundo_ganados", "primer_fallado")),
    ("return_points", "Puntos ganados al resto", "De los puntos que resta él, cuántos gana su pareja", "pct",
     _frac("resto_ganados", "resto_puntos")),
    ("return_first", "Al resto contra primer saque", "De los puntos que resta contra un primer saque, cuántos gana su pareja",
     "pct", _frac("resto_vs_1o_ganados", "resto_vs_1o")),
    ("return_second", "Al resto contra segundo saque", "De los puntos que resta contra un segundo saque, cuántos gana su pareja",
     "pct", _frac("resto_vs_2o_ganados", "resto_vs_2o")),
]
NEEDS_FAULTS = {"first_in", "first_won", "second_won", "return_first", "return_second"}
TEAM_METRICS = [
    ("points", "Puntos ganados", "Puntos que gana la pareja, del total jugado", "pct", _frac("puntos", "jugados")),
    ("by_winner", "Con winners propios", "Puntos que gana con un winner o un smash", "int", lambda c: c["por_winner"]),
    ("by_error", "Por errores del rival", "Puntos que gana porque falla la otra pareja", "int",
     lambda c: c["por_no_forzado"] + c["por_forzado"]),
    ("by_double_fault", "Por dobles faltas del rival", "Puntos que gana por doble falta de la otra pareja", "int",
     lambda c: c["por_doble_falta"]),
    ("by_unknown", "Sin apuntar cómo", "Puntos ganados en los que no se dijo cómo acabaron", "int",
     lambda c: c["por_sin_apuntar"]),
    ("serve_points", "Puntos ganados al saque", "De los puntos en que saca la pareja, cuántos gana", "pct",
     _frac("ganados_saque", "puntos_saque")),
    ("return_points", "Puntos ganados al resto", "De los puntos en que resta la pareja, cuántos gana", "pct",
     _frac("ganados_resto", "puntos_resto")),
    ("serve_games", "Juegos ganados al saque", "De los juegos en que saca la pareja, cuántos gana", "frac",
     _frac("juegos_saque_ganados", "juegos_saque")),
    ("breaks", "Breaks", "Juegos que gana cuando saca la otra pareja", "int", lambda c: c["breaks"]),
    ("break_points", "Bolas de break", "Puntos con los que podía ganar un juego al resto", "int", lambda c: c["bolas_break"]),
    ("break_saved", "Bolas de break salvadas", "De las bolas de break en contra, cuántas salva", "frac",
     _frac("break_salvadas", "bolas_break_contra")),
    ("tiebreak_points", "Puntos en el tie-break", "Puntos ganados en los tie-breaks", "int", lambda c: c["tb_puntos"]),
    ("streak", "Racha más larga", "Más puntos seguidos ganados", "int", lambda c: c["racha"]),
]


def to_dict(res: dict, match: Match, points: list[Point]) -> dict:
    """Lo que calcula `compute`, listo para JSON (tarjetas y gráficos de la web)."""
    P, T, points, match = res["players"], res["teams"], res["points"], res["match"]
    counted = [p for p in points if p.counts]
    faults = any(c["saque_visto"] for c in P.values())
    mine = [m for m in PLAYER_METRICS if faults or m[0] not in NEEDS_FAULTS]
    players = [{"name": n, "team": t, **{k: fn(P[n]) for k, _, _, _, fn in mine}}
               for t in ("A", "B") for n in match.teams[t]]
    teams = {t: {"names": match.teams[t], **{k: fn(Counter({**T[t], "jugados": len(counted)})) for k, _, _, _, fn in TEAM_METRICS}}
             for t in ("A", "B")}
    sets = []
    for i in sorted({len(p.before.sets) for p in counted}):
        own = [p for p in counted if len(p.before.sets) == i]
        final = next((p.after for p in points if len(p.after.sets) > i), own[-1].after)
        sets.append({"n": i + 1, "games": list(final.sets[i] if len(final.sets) > i else final.games),
                     "done": len(final.sets) > i, "points": len(own),
                     "won": [sum(p.winner == t for p in own) for t in ("A", "B")],
                     "start": round(own[0].start, 2), "duration_s": round(own[-1].end - own[0].start, 1)})
    momentum, diff = [], 0
    for i, p in enumerate(counted):
        diff += 1 if p.winner == "A" else -1
        momentum.append({"i": i + 1, "start": round(p.start, 2), "set": len(p.before.sets) + 1, "diff": diff,
                         "winner": p.winner, "score": str(p.after), "duration_s": round(p.duration, 1)})
    durs = [p.duration for p in counted]
    longest = max(counted, key=lambda p: p.duration, default=None)
    metric = lambda scope, ms: [{"key": k, "label": l, "help": h, "scope": scope, "fmt": f} for k, l, h, f, _ in ms]
    return {
        "players": players, "teams": teams, "sets": sets, "momentum": momentum,
        "metrics": metric("player", mine) + metric("team", TEAM_METRICS),
        "games": [{"set": len(g.before.sets) + 1, "before": list(g.before.games), "tiebreak": g.tiebreak,
                   "server": g.points[0].server, "server_team": g.before.server_team,
                   "points": "".join(p.winner for p in g.points), "winner": g.winner, "result": g.result,
                   "start": round(g.points[0].start, 2)} for g in res["games"]],
        "summary": {"points": len(counted), "extra": len(points) - len(counted),
                    "duration_s": round(points[-1].end - points[0].start, 1) if points else 0.0,
                    "play_s": round(sum(durs), 1), "longest_s": round(max(durs, default=0.0), 1),
                    "longest_start": round(longest.start, 2) if longest else None,
                    "avg_s": round(sum(durs) / len(durs), 1) if durs else 0.0,
                    "unexplained": sum(T[t]["por_sin_apuntar"] for t in ("A", "B"))}}
