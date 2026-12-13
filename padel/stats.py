"""Estadísticas por jugador y por pareja a partir de los puntos (etiquetados a mano o detectados).

Cada punto necesita: start, end, winner (A/B), server, end_type (winner | smash | error | no_forzado |
forzado | doble_falta), by (quién lo terminó) y opcionalmente first_serve_fault.
Los puntos que "sobran" (mala cuenta) cuentan para golpes y errores, pero no para el marcador.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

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
    first_fault: bool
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
    reves = next(n for n in match.teams[rec_team] if n != drive)
    return drive if sum(p.before.points) % 2 == 0 else reves


# en la pestaña «¿Quién ganó?» se apunta solo winner / error / smash / doble falta: el smash es un winner
# (y se cuenta aparte) y el error, sin distinguir forzado o no, va con los errores
KIND = {"smash": "winner", "error": "no_forzado"}


def compute(points: list[Point], match: Match) -> dict:
    team_of = {n: t for t, names in match.teams.items() for n in names}
    players = [n for t in ("A", "B") for n in match.teams[t]]
    P = {n: Counter() for n in players}
    T = {t: Counter() for t in ("A", "B")}
    dur = defaultdict(list)

    for p in points:
        kind = KIND.get(p.end_type, p.end_type)
        if p.by in P:
            P[p.by][kind] += 1
            P[p.by]["smash"] += p.end_type == "smash"
            if kind in ("no_forzado", "forzado"):
                P[p.by]["errores"] += 1
                if _key_point(p):
                    P[p.by]["errores_clave"] += 1
            dur[p.by].append(p.duration)
            kp = _key_point(p)
            if kp:
                P[p.by][f"{kind}_clave"] += 1
            if p.duration >= 15:
                P[p.by][f"{kind}_largo"] += 1
        if kind == "forzado":           # error forzado: lo provoca la pareja contraria
            T[p.winner]["forzados_provocados"] += 1
        if not p.counts:
            T[p.winner]["sobra"] += 1
            continue
        T[p.winner]["puntos"] += 1
        T[p.winner][f"por_{kind}"] += 1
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
            r["resto_vs_2o"] += p.first_fault
            r["resto_vs_2o_ganados"] += p.first_fault and p.winner != srv_team
            r["resto_vs_1o_ganados"] += (not p.first_fault) and p.winner != srv_team
        if p.server in P:
            s = P[p.server]
            s["saque_puntos"] += 1
            s["saque_ganados"] += p.winner == srv_team
            s["primer_fallado"] += p.first_fault
            if p.first_fault:
                s["segundo_ganados"] += p.winner == srv_team
            else:
                s["primero_ganados"] += p.winner == srv_team

    # juegos al saque: puntos que cuentan agrupados por juego (fuera de tie-breaks)
    games: dict[tuple, list[Point]] = defaultdict(list)
    for p in points:
        if p.counts and not p.before.tiebreak:
            games[(p.before.sets, p.before.games)].append(p)
    for pts in games.values():
        last = pts[-1]
        if (last.after.sets, last.after.games) == (last.before.sets, last.before.games):
            continue                           # juego sin terminar
        server = pts[0].server
        srv_team = team_of.get(server, pts[0].before.server_team)
        g_winner = last.winner if last.status != "cierre" else _game_winner(last)
        if server in P:
            P[server]["juegos_saque"] += 1
            P[server]["juegos_saque_ganados"] += g_winner == srv_team
        T[srv_team]["juegos_saque"] += 1
        T[srv_team]["juegos_saque_ganados"] += g_winner == srv_team
        T[other(srv_team)]["breaks"] += g_winner != srv_team   # incluye juegos cerrados por mala cuenta

    # racha máxima de puntos seguidos
    run, prev = 0, None
    for p in points:
        if not p.counts:
            continue
        run = run + 1 if p.winner == prev else 1
        prev = p.winner
        T[p.winner]["racha"] = max(T[p.winner]["racha"], run)

    return {"players": P, "teams": T, "dur": dur, "points": points}


def _game_winner(p: Point) -> str:
    """Quién ganó el juego que terminó en este punto, comparando juegos antes y después."""
    if p.after.sets != p.before.sets:
        a, b = p.after.sets[-1]
        return "A" if a > b else "B"
    return "A" if p.after.games[0] > p.before.games[0] else "B"


def render_txt(res: dict, match: Match, title: str) -> str:
    P, T, points = res["players"], res["teams"], res["points"]
    players = [n for t in ("A", "B") for n in match.teams[t]]
    names = {t: "-".join(match.teams[t]) for t in ("A", "B")}
    counted = [p for p in points if p.counts]
    final = points[-1].after if points else None
    W = 14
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
    out.append("  " + " " * 34 + "".join(f"{'(' + t + ')':>{W}}" for t in ("A", "A", "B", "B")))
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
    line("Primeros saques dentro", [_pct(P[n]["saque_puntos"] - P[n]["primer_fallado"], P[n]["saque_puntos"]) for n in players])
    line("Puntos ganados con 1er saque", [_pct(P[n]["primero_ganados"], P[n]["saque_puntos"] - P[n]["primer_fallado"]) for n in players])
    line("Puntos ganados con 2º saque", [_pct(P[n]["segundo_ganados"], P[n]["primer_fallado"]) for n in players])
    out.append("")
    out.append("  Resto")
    line("Puntos al resto ganados", [_pct(P[n]["resto_ganados"], P[n]["resto_puntos"]).split(" ")[0] for n in players])
    line("  (ganados/jugados)", [f"{P[n]['resto_ganados']}/{P[n]['resto_puntos']}" for n in players])
    line("Ganados al resto vs 1er saque", [_pct(P[n]["resto_vs_1o_ganados"], P[n]["resto_puntos"] - P[n]["resto_vs_2o"]) for n in players])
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
    seen = set()
    for p in counted:
        key = (p.before.sets, p.before.games, p.before.tiebreak)
        if key in seen:
            continue
        seen.add(key)
        game_pts = [q for q in counted if (q.before.sets, q.before.games, q.before.tiebreak) == key]
        last = game_pts[-1]
        done = (last.after.sets, last.after.games) != (last.before.sets, last.before.games)
        kind = "tie-break" if p.before.tiebreak else f"saca {p.server or '?'}"
        seq = "".join(q.winner for q in game_pts)
        res = str(last.after).split(" ")[-3 if last.after.sets else -2] if done else "sin terminar"
        g0 = f"{p.before.games[0]}-{p.before.games[1]}"
        out.append(f"  {g0:>5}  {kind:<14} puntos {seq:<16} → {res if done else res}")
    out.append("")
    out.append("Notas: los errores se apuntan al que falla (forzados y no forzados juntos); las dobles faltas van aparte.")
    out.append("Resto: con el marcador par resta el de drive y con el impar el de revés.")
    return "\n".join(out) + "\n"
