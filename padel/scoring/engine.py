"""Marcador de pádel: máquina de estados configurable + decodificador que corrige errores.

`Score` es inmutable y hashable; `Score.point(winner)` devuelve el siguiente estado.

`decode()` recibe, por cada punto detectado, P(gana A) y opcionalmente observaciones
(qué pareja saca, si hubo cambio de lado) y busca la secuencia de ganadores más probable que
sea coherente con las reglas. Ejemplo: si el detector cree que van 30-40 pero en el punto
siguiente saca la otra pareja, la única explicación coherente es que el juego terminó, así que
el decodificador da el punto a quien iba con 40 aunque el detector dijera lo contrario.
"""

from dataclasses import dataclass, field, replace
from math import log

from padel.config import Rules

TEAMS = ("A", "B")
POINT_NAMES = ("0", "15", "30", "40")


def other(team: str) -> str:
    return "B" if team == "A" else "A"


@dataclass(frozen=True)
class Score:
    rules: Rules = field(compare=False, hash=False, repr=False)
    sets: tuple[tuple[int, int], ...] = ()      # sets terminados
    games: tuple[int, int] = (0, 0)
    points: tuple[int, int] = (0, 0)            # en tie-break, puntos del tie-break
    tiebreak: bool = False
    server: int = 0                             # índice en la rotación [A0, B0, A1, B1] (o la que toque)
    rotation: tuple[str, ...] = ("A0", "B0", "A1", "B1")
    tb_first_server: int = 0                    # quién sacó el primer punto del tie-break
    sides_swapped: bool = False                 # False: A en su lado inicial
    finished: bool = False

    # ── consultas ───────────────────────────────────────────────────
    @property
    def server_team(self) -> str:
        return self.rotation[self.server][0]

    @property
    def server_player(self) -> str:
        return self.rotation[self.server]

    @property
    def set_index(self) -> int:
        return len(self.sets)

    def is_final_set(self) -> bool:
        return self.set_index == 2 * self.rules.sets_to_win - 2

    def sets_won(self, team: str) -> int:
        i = TEAMS.index(team)
        return sum(1 for s in self.sets if s[i] > s[1 - i])

    def point_label(self) -> str:
        a, b = self.points
        if self.tiebreak:
            return f"{a}-{b}"
        if a >= 3 and b >= 3:
            if a == b:
                return "40-40"
            return "AD-40" if a > b else "40-AD"
        return f"{POINT_NAMES[min(a, 3)]}-{POINT_NAMES[min(b, 3)]}"

    def __str__(self) -> str:
        done = " ".join(f"{a}-{b}" for a, b in self.sets)
        g = f"{self.games[0]}-{self.games[1]}"
        return f"[{done}] {g} {'FIN' if self.finished else self.point_label()}".replace("[] ", "")

    def game_point_for(self) -> str | None:
        """Pareja que ganaría el juego (o set de tie-break) si gana el siguiente punto."""
        for t in TEAMS:
            if self._wins_game(self._add_point(t)):
                return t
        return None

    # ── transición ──────────────────────────────────────────────────
    def _add_point(self, team: str) -> tuple[int, int]:
        a, b = self.points
        return (a + 1, b) if team == "A" else (a, b + 1)

    def _wins_game(self, pts: tuple[int, int]) -> bool:
        a, b = pts
        hi, lo = max(a, b), min(a, b)
        if self.tiebreak:
            target = self._tiebreak_target()
            return hi >= target and hi - lo >= 2
        if self.rules.golden_point:
            return hi >= 4
        return hi >= 4 and hi - lo >= 2

    def _tiebreak_target(self) -> int:
        if self.is_final_set() and self.rules.final_set == "super_tiebreak":
            return self.rules.super_tiebreak_points
        return self.rules.tiebreak_points

    def point(self, winner: str) -> "Score":
        if self.finished:
            raise ValueError("el partido ya ha terminado")
        pts = self._add_point(winner)
        if not self._wins_game(pts):
            nxt = replace(self, points=pts)
            if self.tiebreak and sum(pts) % 2 == 1:   # en tie-break se cambia de sacador cada 2 puntos (tras el 1º)
                nxt = replace(nxt, server=(self.server + 1) % 4)
            return nxt
        return self._win_game(winner)

    def end_game_early(self, last_winner: str) -> "Score":
        """Los jugadores dieron el juego por terminado contándolo mal: se lo lleva quien iba ganando."""
        if self.points == (0, 0):          # el juego ya había terminado de verdad
            return self
        a, b = self.points
        return self._win_game("A" if a > b else "B" if b > a else last_winner)

    def _win_game(self, winner: str) -> "Score":
        i = TEAMS.index(winner)
        g = list(self.games)
        g[i] += 1
        if self.tiebreak:
            return self._win_set(winner, tuple(g))
        n = self.rules.games_per_set
        if g[i] >= n and g[i] - g[1 - i] >= 2:
            return self._win_set(winner, tuple(g))
        nxt = replace(self, games=tuple(g), points=(0, 0), server=(self.server + 1) % 4)
        if g[0] == n and g[1] == n:
            nxt = replace(nxt, tiebreak=True, tb_first_server=nxt.server)
        if self.rules.side_change in ("odd_games", "odd_games_and_set") and sum(g) % 2 == 1:
            nxt = replace(nxt, sides_swapped=not self.sides_swapped)
        return nxt

    def _win_set(self, winner: str, games: tuple[int, int]) -> "Score":
        sets = self.sets + (games,)
        # tras un tie-break saca primero quien recibió el primer punto del tie-break
        server = (self.tb_first_server + 1) % 4 if self.tiebreak else (self.server + 1) % 4
        nxt = replace(self, sets=sets, games=(0, 0), points=(0, 0), tiebreak=False, server=server)
        if nxt.sets_won(winner) == self.rules.sets_to_win:
            return replace(nxt, finished=True)
        if self.rules.side_change in ("per_set", "odd_games_and_set") or (
                self.rules.side_change == "odd_games" and sum(games) % 2 == 1):
            nxt = replace(nxt, sides_swapped=not self.sides_swapped)
        if nxt.is_final_set() and self.rules.final_set == "super_tiebreak":
            nxt = replace(nxt, tiebreak=True, tb_first_server=nxt.server)
        return nxt


def initial(rules: Rules, first_server_team: str = "A") -> Score:
    rot = ("A0", "B0", "A1", "B1") if first_server_team == "A" else ("B0", "A0", "B1", "A1")
    return Score(rules=rules, rotation=rot)


def replay(score: Score, winners: str, early_game_ends: frozenset[int] = frozenset()) -> list[Score]:
    """Estados *antes* de cada punto (y el final al terminar): len = len(winners) + 1.

    `early_game_ends`: índices de puntos tras los cuales los jugadores dieron el juego por acabado.
    """
    out = [score]
    for i, w in enumerate(winners):
        score = score.point(w)
        if i in early_game_ends:
            score = score.end_game_early(w)
        out.append(score)
    return out


@dataclass
class PlayedPoint:
    winner: str
    server_team: str | None = None   # pareja que sacó este punto, si se sabe
    game_ended: bool = False         # marcado a mano: tras este punto se dio el juego por terminado


def replay_played(start: Score, points: list[PlayedPoint]) -> list[tuple[Score, Score, str]]:
    """Marcador tal y como se jugó, usando el sacador para corregir las malas cuentas.

    El juego termina de verdad cuando cambia el sacador:
    - si cambia con el juego a medias, se dio por terminado → para quien iba ganando ("cierre");
    - si sigue sacando el mismo con el juego ya ganado, esos puntos no cuentan ("sobra").
    Si el sacador no encaja de otra forma se marca "sacador_raro" para revisarlo.
    Devuelve, por punto, (marcador antes, marcador después, estado).
    """
    out, s, last_w, finished_server = [], start, None, None
    for p in points:
        status = "ok"
        if p.server_team and not s.tiebreak and not s.finished:
            if p.server_team != s.server_team:
                if s.points != (0, 0):
                    s, status = s.end_game_early(last_w), "cierre"
                elif p.server_team == finished_server:
                    out.append((s, s, "sobra"))
                    continue
                else:
                    status = "sacador_raro"
        if s.finished:
            out.append((s, s, "sobra"))
            continue
        before = s
        s = s.point(p.winner)
        if p.game_ended:
            s = s.end_game_early(p.winner)
        game_done = (s.games, s.sets) != (before.games, before.sets)
        finished_server = before.server_team if game_done and not before.tiebreak else None
        last_w = p.winner
        out.append((before, s, status))
    return out


# ── decodificación ──────────────────────────────────────────────────
@dataclass
class PointObs:
    """Lo que los detectores dicen de un punto (todas las probabilidades en [0,1], None = no sé)."""
    p_a_wins: float = 0.5
    p_server_a: float | None = None     # P(saca la pareja A en este punto)
    p_sides_swapped: float | None = None
    fixed_winner: str | None = None     # corrección manual: restricción dura


def _ll(p: float | None, event: bool) -> float:
    if p is None:
        return 0.0
    p = min(max(p, 1e-4), 1 - 1e-4)
    return log(p if event else 1 - p)


def decode(obs: list[PointObs], start: Score, beam: int = 256) -> tuple[str, list[Score]]:
    """Beam search sobre secuencias de ganadores. Devuelve (ganadores 'ABAB...', estados antes de cada punto).

    Los estados equivalentes (mismo marcador y sacador) se fusionan quedándonos con el mejor,
    así que con un beam modesto la búsqueda es prácticamente exacta.
    """
    beams: dict[Score, tuple[float, str]] = {start: (0.0, "")}
    for o in obs:
        cand: dict[Score, tuple[float, str]] = {}
        for s, (lp, path) in beams.items():
            if s.finished:
                continue
            # verosimilitud de las observaciones de estado *antes* de jugar el punto
            lp_state = lp + _ll(o.p_server_a, s.server_team == "A") + _ll(o.p_sides_swapped, s.sides_swapped)
            for w in TEAMS:
                if o.fixed_winner and w != o.fixed_winner:
                    continue
                ns = s.point(w)
                total = lp_state + _ll(o.p_a_wins, w == "A")
                if ns not in cand or cand[ns][0] < total:
                    cand[ns] = (total, path + w)
        if not cand:
            raise ValueError("ninguna secuencia de marcador es compatible con las observaciones")
        beams = dict(sorted(cand.items(), key=lambda kv: -kv[1][0])[:beam])
    best = max(beams.values(), key=lambda v: v[0])[1]
    return best, replay(start, best)[:-1]


# ── decodificación tolerante a errores de cuenta ────────────────────
@dataclass
class RallyObs:
    """Lo que se observa de cada punto detectado (probabilidades en [0,1], None = no sé)."""
    p_a_wins: float = 0.5
    p_server_a: float | None = None     # P(saca la pareja A)
    p_server_near: float | None = None  # P(se saca desde el lado cercano a la cámara); con `a_near` en decode_match
    p_near_wins: float | None = None    # P(gana el punto la pareja del lado cercano); con `a_near` en decode_match
    p_even: float | None = None         # P(se saca desde el lado de iguales: suma de puntos par)
    p_real: float = 0.97                # P(es un punto de verdad y no un peloteo detectado por error)
    fixed_winner: str | None = None


@dataclass
class Decoded:
    winner: str | None
    status: str          # ok | cierre (juego dado por acabado antes) | sobra (juego ya acabado) | falso
    before: Score
    after: Score
    confidence: float = 1.0


P_CIERRE = 0.03          # a priori: se cuenta mal y se da el juego por acabado antes de tiempo
P_SOBRA = 0.03           # a priori: se sigue jugando un juego ya terminado
P_SOBRA_MAS = 0.6        # una vez que se sigue, que se juegue otro punto más de ese juego


def _server_near(s: Score, team: str, a_near: bool | None) -> bool | None:
    """¿Saca `team` desde el lado cercano? (A empieza el partido en el lado cercano si `a_near`)."""
    if a_near is None:
        return None
    return (team == "A") == (a_near != s.sides_swapped)


def _step(s: Score, pending: tuple[str, bool] | None, o: RallyObs, a_near: bool | None = None):
    """Explicaciones posibles de un punto observado: (log-prob, estado nuevo, pending nuevo, Decoded).

    `pending` = (pareja que sacaba el juego recién terminado, si ya se están jugando puntos de más)."""
    out = []
    # punto falso: no cambia nada
    if o.p_real < 1:
        out.append((log(max(1 - o.p_real, 1e-6)), s, pending, Decoded(None, "falso", s, s)))
    if s.finished:
        out.append((log(P_SOBRA) + _ll(o.p_server_a, True if pending is None else pending[0] == "A"),
                    s, pending, Decoded(None, "sobra", s, s)))
        return out
    lr = log(max(o.p_real, 1e-6))
    # se sigue jugando el juego que ya terminó: saca el mismo de antes
    if pending is not None:
        team, extra = pending
        out.append((lr + log(P_SOBRA_MAS if extra else P_SOBRA) + _ll(o.p_server_a, team == "A"), s,
                    (team, True), Decoded(None, "sobra", s, s)))
    starts = [(0.0, s, "ok")]
    if s.points != (0, 0) and not s.tiebreak:
        a, b = s.points
        leaders = ["A"] if a > b else ["B"] if b > a else ["A", "B"]
        for ld in leaders:
            starts.append((log(P_CIERRE / len(leaders)), s.end_game_early(ld), "cierre"))
    for lp0, s0, status in starts:
        if s0.finished:
            continue
        lp = lr + lp0 + _ll(o.p_server_a, s0.server_team == "A") + _ll(o.p_even, sum(s0.points) % 2 == 0)
        near = _server_near(s0, s0.server_team, a_near)
        if near is not None:
            lp += _ll(o.p_server_near, near)
        for w in TEAMS:
            if o.fixed_winner and w != o.fixed_winner:
                continue
            ns = s0.point(w)
            game_done = (ns.games, ns.sets) != (s0.games, s0.sets)
            np_ = (s0.server_team, False) if game_done and not s0.tiebreak else None
            # relativo a no saber nada (0.5): un punto sin información no cuesta más que uno de más o falso
            lw = 0.0 if o.fixed_winner else _ll(o.p_a_wins, w == "A") - log(0.5)
            w_near = _server_near(s0, w, a_near)          # ¿la pareja w juega en el lado cercano?
            if not o.fixed_winner and o.p_near_wins is not None and w_near is not None:
                lw += _ll(o.p_near_wins, w_near) - log(0.5)
            out.append((lp + lw, ns, np_, Decoded(w, status, s, ns)))
    return out


def decode_match(obs: list[RallyObs], start: Score, end_score=None, beam: int = 512,
                 forced: dict[int, str] | None = None, a_near: bool | None = None) -> tuple[float, list[Decoded]]:
    """Busca la explicación más probable de toda la secuencia: quién ganó cada punto y dónde se contó mal.

    Cuando cambia el sacador el juego tiene que haber terminado; si las cuentas no cuadran, el
    decodificador vuelve atrás y reparte los puntos del juego de la forma más coherente (o lo cierra
    antes / descarta puntos sobrantes, con una penalización). `end_score(score) -> log-bonus` permite
    imponer un resultado conocido. `forced` fija el estado de algunos puntos ({i: 'A'|'B'|'falso'...}).
    `a_near`: si la pareja A empieza en el lado cercano a la cámara (para usar `p_server_near`).
    """
    beams: dict[tuple[Score, tuple | None], tuple[float, tuple]] = {(start, None): (0.0, ())}
    for i, o in enumerate(obs):
        cand: dict = {}
        for (s, pend), (lp, path) in beams.items():
            for dl, ns, np_, d in _step(s, pend, o, a_near):
                if forced and i in forced and forced[i] not in (d.winner, d.status):
                    continue
                key, tot = (ns, np_), lp + dl
                if key not in cand or cand[key][0] < tot:
                    cand[key] = (tot, path + (d,))
        if not cand:
            raise ValueError("ninguna secuencia de marcador es compatible con las observaciones")
        beams = dict(sorted(cand.items(), key=lambda kv: -kv[1][0])[:beam])
    if end_score is not None:
        beams = {k: (v[0] + end_score(k[0]), v[1]) for k, v in beams.items()}
    lp, path = max(beams.values(), key=lambda v: v[0])
    return lp, list(path)


def decode_with_confidence(obs: list[RallyObs], start: Score, end_score=None, beam: int = 512) -> list[Decoded]:
    """Como `decode_match`, y además la confianza de cada punto: cuánto peor es la mejor explicación
    en la que ese punto tiene otro resultado (otro ganador o estado)."""
    best_lp, path = decode_match(obs, start, end_score, beam)
    for i, d in enumerate(path):
        alts = []
        for alt in ("A", "B", "falso", "sobra"):
            if alt in (d.winner, d.status):
                continue
            try:
                lp, _ = decode_match(obs, start, end_score, beam // 4, forced={i: alt})
                alts.append(lp)
            except ValueError:
                pass
        gap = best_lp - max(alts) if alts else 20.0
        d.confidence = float(1 / (1 + __import__("math").exp(-gap)))
    return path
