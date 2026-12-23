"""Marcador de pádel: máquina de estados configurable + decodificador que corrige errores.

`Score` es inmutable y hashable; `Score.point(winner)` devuelve el siguiente estado.

`decode()` recibe, por cada punto detectado, P(gana A) y opcionalmente observaciones
(qué pareja saca, si hubo cambio de lado) y busca la secuencia de ganadores más probable que
sea coherente con las reglas. Ejemplo: si el detector cree que van 30-40 pero en el punto
siguiente saca la otra pareja, la única explicación coherente es que el juego terminó, así que
el decodificador da el punto a quien iba con 40 aunque el detector dijera lo contrario.
"""

from dataclasses import dataclass, field, replace
from heapq import nlargest
from math import exp, log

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
        """Pareja que ganaría el juego (o set de tie-break) si gana el siguiente punto. En el punto de oro
        (40-40) lo ganan las dos: cuenta para la que resta, que es la que tiene la bola de break."""
        ts = [] if self.finished else [t for t in TEAMS if self._wins_game(self._add_point(t))]
        if len(ts) == 2:
            return other(self.server_team)
        return ts[0] if ts else None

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

    @property
    def super_tiebreak(self) -> bool:
        """¿Se juega ahora el súper tie-break que hace de último set? (empieza con 0-0 en juegos)"""
        return self.tiebreak and self.games == (0, 0)

    def _tiebreak_target(self) -> int:
        return self.rules.super_tiebreak_points if self.super_tiebreak else self.rules.tiebreak_points

    def point(self, winner: str) -> "Score":
        if self.finished:
            raise ValueError("el partido ya ha terminado")
        pts = self._add_point(winner)
        if not self._wins_game(pts):
            if not self.tiebreak and min(pts) >= 4:   # iguales otra vez: es el mismo marcador que 40-40
                pts = (3, 3)
            nxt = replace(self, points=pts)
            if self.tiebreak and sum(pts) % 2 == 1:   # en tie-break se cambia de sacador cada 2 puntos (tras el 1º)
                nxt = replace(nxt, server=(self.server + 1) % 4)
            return nxt
        return replace(self, points=pts)._win_game(winner)

    def end_game_early(self, last_winner: str) -> "Score":
        """Los jugadores dieron el juego por terminado contándolo mal: se lo lleva quien iba ganando."""
        if self.points == (0, 0):          # el juego ya había terminado de verdad
            return self
        a, b = self.points
        return self._win_game("A" if a > b else "B" if b > a else last_winner)

    def _win_game(self, winner: str) -> "Score":
        i = TEAMS.index(winner)
        if self.super_tiebreak:            # el súper tie-break se apunta con sus puntos: 10-7
            pts = self.points if self.points[i] > self.points[1 - i] else tuple(self.points[1 - i] + (k == i) for k in (0, 1))
            return self._win_set(winner, pts)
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
    set_range: tuple[int, int | None] | None = None   # (primer, último) set en que puede estar el punto, por su hora


@dataclass
class Decoded:
    winner: str | None
    status: str          # ok | cierre (antes se dio el juego por acabado) | sobra (juego ya acabado) | falso
    before: Score        # marcador con el que se jugó (en un «cierre», ya con el juego anterior apuntado)
    after: Score
    confidence: float = 1.0


P_CIERRE = 0.03          # a priori: se cuenta mal y se da el juego por acabado antes de tiempo
P_SOBRA = 0.03           # a priori: se sigue jugando un juego ya terminado
P_SOBRA_MAS = 0.6        # una vez que se sigue, que se juegue otro punto más de ese juego
P_SOBRA_FIN = 0.9        # lo mismo con el partido terminado (se quedan jugando por jugar)
LL_RESULTADO = -30.0     # por cada set que no sale como el resultado conocido
LL_OTRO_SET = -8.0       # por cada punto que cae en un set que no es el que toca por la hora
LL_SALTO = -8.0          # el set acabó y faltan puntos por ver: se pasa al siguiente…
LL_SALTO_JUEGO = -4.0    # …y por cada juego que falta
PODA = 60.0              # una explicación e^60 veces peor que la mejor ya no se recupera


def set_possible(games: tuple[int, int], rules: Rules, final: bool = False) -> bool:
    """¿Es un set acabado según las reglas? (el último de un partido a medias puede no serlo)"""
    hi, lo, n = max(games), min(games), rules.games_per_set
    if final and rules.final_set == "super_tiebreak":
        t = rules.super_tiebreak_points
        return (hi, lo) == (1, 0) or (hi == t and lo <= t - 2) or (hi > t and hi - lo == 2)
    return (hi == n and lo <= n - 2) or (hi == n + 1 and lo in (n - 1, n))


class _Node:
    """Un marcador con lo que el decodificador consulta una y otra vez ya calculado."""
    __slots__ = ("s", "a_serves", "swapped", "even", "finished", "set", "graph", "_next", "_close", "_jump")

    def __init__(self, s: Score, graph: "_Graph"):
        self.s, self.graph = s, graph
        self.a_serves = s.server_team == "A"
        self.swapped, self.finished, self.set = s.sides_swapped, s.finished, len(s.sets)
        self.even = sum(s.points) % 2 == 0
        self._next: dict = {}
        self._close: list | None = None
        self._jump: dict = {}

    def next(self, w: str) -> tuple["_Node", bool]:
        """(marcador tras ganar `w` el punto, si con eso acaba un juego que no es un tie-break)"""
        r = self._next.get(w)
        if r is None:
            ns = self.s.point(w)
            done = (ns.games, ns.sets) != (self.s.games, self.s.sets) and not self.s.tiebreak
            r = self._next[w] = (self.graph.node(ns), done)
        return r

    def closings(self) -> list["_Node"]:
        """El juego dado por acabado con lo que se llevaba: para quien iba ganando (en iguales, para cualquiera)."""
        if self._close is None:
            a, b = self.s.points
            lead = [] if (a, b) == (0, 0) or self.s.tiebreak else ["A"] if a > b else ["B"] if b > a else ["A", "B"]
            self._close = [self.graph.node(self.s.end_game_early(w)) for w in lead]
        return self._close

    def jump(self, k: int, known: tuple | None) -> tuple["_Node", int] | None:
        """El principio del set `k` aunque falten puntos por ver, y cuántos juegos faltan."""
        key = (k, known)
        if key not in self._jump:
            r = _jump_to_set(self.s, k, known)
            self._jump[key] = r and (self.graph.node(r[0]), r[1])
        return self._jump[key]


class _Graph:
    """Los marcadores ya visitados con unas reglas (se comparte entre llamadas: siempre son los mismos)."""
    MAX = 200_000

    def __init__(self):
        self.nodes: dict[Score, _Node] = {}

    def node(self, s: Score) -> _Node:
        n = self.nodes.get(s)
        return n if n is not None else self.nodes.setdefault(s, _Node(s, self))


_graphs: dict[str, _Graph] = {}


def _graph(rules: Rules) -> _Graph:
    key = rules.model_dump_json()
    g = _graphs.get(key)
    if g is None or len(g.nodes) > _Graph.MAX:
        g = _graphs[key] = _Graph()
    return g


def _jump_to_set(s: Score, k: int, known: tuple | None) -> tuple[Score, int] | None:
    """Marcador al empezar el set `k` si los sets que faltan acabaron como en `known` (sin resultado
    conocido, como fueran al dejar de verse). None si no puede ser."""
    missing = 0
    while len(s.sets) < k:
        if s.finished:
            return None
        i = len(s.sets)
        if known and i < len(known):
            end = known[i]
            if s.super_tiebreak:
                end = s.points if end == (1, 0) or end == (0, 1) else end
            elif end[0] < s.games[0] or end[1] < s.games[1] or tuple(end) == s.games:
                return None
        else:
            end = s.points if s.super_tiebreak else s.games
        if s.super_tiebreak:
            missing, played, left, swapped = missing + 1, 1, 1, s.sides_swapped
        else:
            left, swapped, played = sum(end) - sum(s.games), s.sides_swapped, sum(end)
            missing += left
            if s.rules.side_change in ("odd_games", "odd_games_and_set"):
                swapped ^= sum(g % 2 for g in range(sum(s.games) + 1, played)) % 2 == 1
        server = (s.tb_first_server + 1) % 4 if s.tiebreak else (s.server + left) % 4
        if s.rules.side_change in ("per_set", "odd_games_and_set") or (
                s.rules.side_change == "odd_games" and played % 2 == 1):
            swapped = not swapped
        s = replace(s, sets=s.sets + (tuple(end),), games=(0, 0), points=(0, 0), tiebreak=False, server=server,
                    sides_swapped=swapped)
        if max(s.sets_won("A"), s.sets_won("B")) >= s.rules.sets_to_win:
            return None                       # el partido ya habría acabado: no hay set `k`
        if s.is_final_set() and s.rules.final_set == "super_tiebreak":
            s = replace(s, tiebreak=True, tb_first_server=s.server)
    return s, missing


def _bad_sets(s: Score, known: tuple | None) -> int:
    """Cuántos sets no cuadran con el resultado conocido, contando el que se está jugando si ya no puede acabar
    igual. El vídeo puede no tener todos los sets: los que no se ven no cuentan."""
    if not known:
        return 0
    bad = 0
    for i, st in enumerate(s.sets):
        if i >= len(known):
            bad += 1
        elif i == 2 * s.rules.sets_to_win - 2 and s.rules.final_set == "super_tiebreak" and max(known[i]) == 1:
            bad += (st[0] > st[1]) != (known[i][0] > known[i][1])     # el súper tie-break apuntado como 1-0
        else:
            bad += st != known[i]
    if not s.finished and not s.super_tiebreak and len(s.sets) < len(known):
        k = known[len(s.sets)]
        bad += s.games[0] > k[0] or s.games[1] > k[1]
    return bad


def _lr(p: float | None, event: bool) -> float:
    """Cuánto apoya una observación a que pase `event`, comparado con no saber nada (0,5 → 0). Así las
    explicaciones que no dicen nada de esa observación (punto falso, juego ya acabado) compiten en igualdad."""
    return 0.0 if p is None else _ll(p, event) - log(0.5)


def decode_match(obs: list[RallyObs], start: Score, end_score=None, beam: int = 512,
                 forced: dict[int, str] | None = None, a_near: bool | None = None,
                 known: list[tuple[int, int]] | None = None, complete: bool = False) -> tuple[float, list[Decoded]]:
    """Busca la explicación más probable de toda la secuencia: quién ganó cada punto y dónde se contó mal.

    Cuando cambia el sacador el juego tiene que haber terminado; si las cuentas no cuadran, el
    decodificador vuelve atrás y reparte los puntos del juego de la forma más coherente (o lo cierra
    antes / descarta puntos sobrantes, con una penalización). `end_score(score) -> log-bonus` permite
    premiar o castigar el marcador final. `forced` fija el estado de algunos puntos ({i: 'A'|'B'|'falso'...}).
    `a_near`: si la pareja A empieza en el lado cercano a la cámara (para usar `p_server_near`).
    `known`: resultado de los sets; se tiene en cuenta según se avanza (no solo al final), para no perder
    por el camino las explicaciones que cuadran. `complete`: el vídeo llega hasta el final de `known`.
    """
    graph = _graph(start.rules)
    known = tuple(tuple(k) for k in known) if known else None
    first = graph.node(start)
    bad: dict[_Node, int] = {}

    def pen(n: _Node) -> float:
        b = bad.get(n)
        if b is None:
            b = bad[n] = _bad_sets(n.s, known)
        return LL_RESULTADO * b

    l_cierre, l_sobra, l_mas, l_fin = log(P_CIERRE), log(P_SOBRA), log(P_SOBRA_MAS), log(P_SOBRA_FIN)
    # (marcador, juego recién terminado) → (log-prob, camino). El juego recién terminado es (¿sacaba A?, ¿lados
    # cambiados entonces?, ¿se están jugando ya puntos de más?); el camino, una lista enlazada hacia atrás.
    beams: dict = {(first, None): (pen(first), None)}
    for i, o in enumerate(obs):
        cand: dict = {}
        want = forced.get(i) if forced else None
        fixed = o.fixed_winner
        l_real, l_false = log(max(o.p_real, 1e-6)), log(max(1 - o.p_real, 1e-6))
        srv = {True: _lr(o.p_server_a, True), False: _lr(o.p_server_a, False)}
        near = {True: _lr(o.p_server_near, True), False: _lr(o.p_server_near, False)} if a_near is not None \
            else {True: 0.0, False: 0.0}
        even = {True: _lr(o.p_even, True), False: _lr(o.p_even, False)}
        win = {w: 0.0 if fixed else _lr(o.p_a_wins, w == "A") for w in TEAMS}
        nwin = {True: _lr(o.p_near_wins, True), False: _lr(o.p_near_wins, False)} \
            if a_near is not None and not fixed else {True: 0.0, False: 0.0}
        # serve[A saca][lados cambiados]: lo que dice el lado de saque
        serve = {a: {sw: srv[a] + near[a == (a_near != sw)] for sw in (True, False)} for a in (True, False)}
        wins = {w: {sw: win[w] + nwin[(w == "A") == (a_near != sw)] for sw in (True, False)}
                for w in TEAMS if not fixed or w == fixed}
        lo, hi = o.set_range or (0, None)

        def add(node, pend, tot, back, winner, status, before):
            c = cand.get((node, pend))
            if c is None or c[0] < tot:
                cand[(node, pend)] = (tot, (back, winner, status, before, node))

        for (n, pend), (lp, back) in beams.items():
            if o.p_real < 1 and not fixed and want in (None, "falso"):     # punto falso: no cambia nada
                add(n, pend, lp + l_false, back, None, "falso", n)
            if want in (None, "sobra"):
                if n.finished:
                    add(n, (True, True, True), lp + (l_fin if pend and pend[2] else l_sobra), back, None, "sobra", n)
                elif pend is not None:     # se sigue jugando el juego que ya terminó: saca el mismo de antes
                    a, sw, more = pend
                    add(n, (a, sw, True), lp + l_real + (l_mas if more else l_sobra) + serve[a][sw], back, None,
                        "sobra", n)
            if n.finished:
                continue
            starts = [(0.0, n, "ok")]
            closed = n.closings()
            for c in closed:
                starts.append((l_cierre - log(len(closed)), c, "cierre"))
            if n.set < lo:
                j = n.jump(lo, known)
                if j:
                    starts.append((LL_SALTO + LL_SALTO_JUEGO * j[1], j[0], "cierre"))
            for lp0, n0, status in starts:
                if n0.finished:
                    continue
                if n0.set < lo:
                    lp0 += LL_OTRO_SET * (lo - n0.set)
                elif hi is not None and n0.set > hi:
                    lp0 += LL_OTRO_SET * (n0.set - hi)
                base = lp + l_real + lp0 + serve[n0.a_serves][n0.swapped] + even[n0.even] - pen(n)
                for w, lw in wins.items():
                    if want is not None and want not in (w, status):
                        continue
                    ns, game_done = n0.next(w)
                    add(ns, (n0.a_serves, n0.swapped, False) if game_done else None,
                        base + lw[n0.swapped] + pen(ns), back, w, status, n0)
        if not cand:
            raise ValueError("ninguna secuencia de marcador es compatible con las observaciones")
        beams = _prune(cand, beam)
    # al acabar el vídeo: el último juego pudo darse por terminado con el último punto
    best = None
    for (n, _), (lp, back) in beams.items():
        ends = [(0.0, n)]
        if complete and known and back is not None:
            closed = n.closings()
            ends += [(l_cierre - log(len(closed)), c) for c in closed]
        for le, e in ends:
            tot = lp + le + pen(e) - pen(n) + (end_score(e.s) if end_score else 0.0)
            if complete and known:
                tot += LL_RESULTADO * max(0, len(known) - len(e.s.sets)) if not _as_known(e.s, known) else 0.0
            if best is None or tot > best[0]:
                best = (tot, back, e)
    lp, back, end = best
    path = []
    while back is not None:
        prev, w, status, before, after = back
        path.append(Decoded(w, status, before.s, after.s))
        back = prev
    path.reverse()
    if path and path[-1].after != end.s:
        path[-1].after = end.s
    return lp, path


def _as_known(s: Score, known: tuple) -> bool:
    """¿El marcador es justo el resultado conocido, aunque el último set se quedara a medias?"""
    return s.sets == known or (s.sets == known[:-1] and s.games == known[-1] and not s.finished)


def _prune(cand: dict, beam: int) -> dict:
    top = max(v[0] for v in cand.values()) - PODA
    keep = [kv for kv in cand.items() if kv[1][0] >= top]
    if len(keep) > beam:
        keep = nlargest(beam, keep, key=lambda kv: kv[1][0])
    return dict(keep)


def decode_with_confidence(obs: list[RallyObs], start: Score, end_score=None, beam: int = 512, **kw) -> list[Decoded]:
    """Como `decode_match`, y además la confianza de cada punto: cuánto peor es la mejor explicación
    en la que ese punto tiene otro resultado (otro ganador o estado)."""
    best_lp, path = decode_match(obs, start, end_score, beam, **kw)
    for i, d in enumerate(path):
        alts = []
        for alt in ("A", "B", "falso", "sobra"):
            if alt in (d.winner, d.status):
                continue
            try:
                lp, _ = decode_match(obs, start, end_score, max(32, beam // 4), forced={i: alt}, **kw)
                alts.append(lp)
            except ValueError:
                pass
        gap = best_lp - max(alts) if alts else 20.0
        d.confidence = 1 / (1 + exp(-max(-50.0, min(50.0, gap))))
    return path
