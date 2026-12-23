from padel.config import Rules
from padel.scoring.engine import PlayedPoint, PointObs, decode, initial, replay, replay_played

GOLD = Rules(golden_point=True)
ADV = Rules(golden_point=False)


def test_game_with_golden_point():
    s = replay(initial(GOLD), "AAABBB")[-1]
    assert s.point_label() == "40-40"
    s = s.point("B")
    assert s.games == (0, 1) and s.points == (0, 0)


def test_game_with_advantage():
    s = replay(initial(ADV), "AAABBB")[-1].point("B")
    assert s.point_label() == "40-AD"
    s = s.point("A")
    assert s.point_label() == "40-40"
    s = s.point("A").point("A")
    assert s.games == (1, 0)


def test_serve_rotation_alternates_teams_and_players():
    s = initial(GOLD, "A")
    servers = []
    for _ in range(4):
        servers.append(s.server_player)
        s = replay(s, "AAAA")[-1]
    assert servers == ["A0", "B0", "A1", "B1"]


def test_set_and_tiebreak():
    s = initial(GOLD)
    s = replay(s, "AAAA" * 5 + "BBBB" * 5)[-1]   # 5-5
    s = replay(s, "AAAA" + "BBBB")[-1]           # 6-6
    assert s.tiebreak
    s = replay(s, "A" * 6 + "B" * 6)[-1]          # 6-6 en el tie-break: sigue
    assert s.tiebreak and s.points == (6, 6)
    s = replay(s, "AA")[-1]
    assert s.sets == ((7, 6),) and not s.tiebreak and s.games == (0, 0)


def test_tiebreak_serve_changes_after_first_point_then_every_two():
    s = initial(GOLD)
    s = replay(s, ("AAAA" + "BBBB") * 6)[-1]
    assert s.tiebreak
    order = []
    for _ in range(5):
        order.append(s.server_player)
        s = s.point("A" if len(order) % 2 else "B")
    assert order[0] != order[1] and order[1] == order[2] and order[2] != order[3]


def test_side_change_per_set_only():
    s = replay(initial(GOLD), "AAAA")[-1]
    assert not s.sides_swapped
    s = replay(initial(GOLD), "AAAA" * 6)[-1]
    assert s.sides_swapped and s.sets == ((6, 0),)
    odd = replay(initial(Rules(side_change="odd_games")), "AAAA")[-1]
    assert odd.sides_swapped


def test_side_change_odd_games_at_set_end():
    # 6-4 (10 juegos, par): tras el juego 9 cambian; la regla oficial no cambia al acabar el set
    games = ("AAAA" + "BBBB") * 4 + "AAAA" * 2
    official = replay(initial(Rules(side_change="odd_games")), games)[-1]
    assert official.sets == ((6, 4),) and official.sides_swapped
    # con «además siempre al acabar el set» cambian también ahí
    ours = replay(initial(Rules(side_change="odd_games_and_set")), games)[-1]
    assert ours.sets == ((6, 4),) and not ours.sides_swapped
    # 6-3 (impar): ambas reglas cambian al acabar el set
    games = ("AAAA" + "BBBB") * 3 + "AAAA" * 3
    assert replay(initial(Rules(side_change="odd_games")), games)[-1].sides_swapped == \
        replay(initial(Rules(side_change="odd_games_and_set")), games)[-1].sides_swapped


def test_match_finishes():
    s = replay(initial(GOLD), "AAAA" * 12)[-1]
    assert s.finished and s.sets == ((6, 0), (6, 0))


def test_decoder_fixes_30_40_using_server_change():
    # Juego 1: B gana 3 puntos y A 2 → 30-40. El detector se equivoca en el 6º punto
    # (cree que lo gana A, 55%), pero en el punto 7 claramente saca la pareja B → el juego acabó.
    winners = "BBAAB" + "A"
    obs = [PointObs(p_a_wins=0.1 if w == "B" else 0.9, p_server_a=0.9) for w in winners[:5]]
    obs.append(PointObs(p_a_wins=0.55, p_server_a=0.9))     # el punto dudoso
    obs.append(PointObs(p_a_wins=0.5, p_server_a=0.05))     # siguiente punto: saca B
    best, states = decode(obs, initial(GOLD, "A"))
    assert best[:6] == "BBAABB"
    assert states[6].games == (0, 1) and states[6].server_team == "B"


def test_decoder_respects_manual_fix():
    obs = [PointObs(p_a_wins=0.99) for _ in range(4)]
    obs[2] = PointObs(p_a_wins=0.99, fixed_winner="B")
    best, _ = decode(obs, initial(GOLD))
    assert best == "AABA"


def test_players_end_game_early_by_miscounting():
    # 40-15 y los jugadores creen que el juego ya ha acabado: el juego para A y saca la otra pareja
    states = replay(initial(GOLD, "A"), "AABA" + "B", early_game_ends=frozenset({3}))
    assert states[4].games == (1, 0) and states[4].points == (0, 0) and states[4].server_team == "B"
    assert states[5].point_label() == "0-15"


def _played(winners, servers):
    return [PlayedPoint(w, srv) for w, srv in zip(winners, servers)]


def test_server_change_mid_game_closes_game_for_leader():
    # 40-15 para A y en el siguiente punto ya saca B: se dio el juego por terminado
    out = replay_played(initial(ADV, "A"), _played("AABA" + "B", "AAAA" + "B"))
    assert out[4][2] == "cierre"
    assert out[4][1].games == (1, 0) and out[4][1].point_label() == "0-15"


def test_extra_points_after_game_won_do_not_count():
    # B gana el juego al resto (saca A), pero A sigue sacando dos puntos más: sobran
    out = replay_played(initial(ADV, "A"), _played("BBBB" + "AB" + "A", "AAAA" + "AA" + "B"))
    assert out[3][1].games == (0, 1)
    assert [st for _, _, st in out[4:6]] == ["sobra", "sobra"]
    assert out[6][1].games == (0, 1) and out[6][1].point_label() == "15-0" and out[6][2] == "ok"


def _obs_from(points, rules=ADV, first="A", p_win=0.8):
    """Observaciones simuladas a partir de un partido 'real' (ganador ruidoso, sacador cierto)."""
    from padel.scoring.engine import RallyObs
    s, obs = initial(rules, first), []
    for w in points:
        obs.append(RallyObs(p_a_wins=p_win if w == "A" else 1 - p_win, p_server_a=0.99 if s.server_team == "A" else 0.01))
        s = s.point(w)
    return obs, s


def test_decode_match_uses_server_change_to_fix_wrong_winner():
    from padel.scoring.engine import decode_match
    obs, _ = _obs_from("AAAA" + "BBBB")
    obs[3].p_a_wins = 0.2            # el detector se equivoca en el punto que cierra el juego
    _, path = decode_match(obs, initial(ADV, "A"))
    assert [d.winner for d in path[:4]] == list("AAAA")
    assert path[4].before.games == (1, 0)


def test_decode_match_detects_early_close_and_extra_points():
    from padel.scoring.engine import RallyObs, decode_match
    S, N = 0.99, 0.01
    # A saca; tras 40-15 se da el juego por acabado (cierre) y saca B
    obs = [RallyObs(0.9, S), RallyObs(0.9, S), RallyObs(0.005, S), RallyObs(0.9, S), RallyObs(0.5, N), RallyObs(0.5, N)]
    _, path = decode_match(obs, initial(ADV, "A"))
    # el punto del cierre ya se juega con el juego anterior apuntado (igual que en replay_played)
    assert path[4].status == "cierre" and path[3].after.point_label() == "40-15"
    assert path[4].before.games == (1, 0) and path[4].before.server_team == "B"
    # A gana 4-0 pero sigue sacando dos puntos más (sobran) y luego saca B
    obs = [RallyObs(0.995, S)] * 4 + [RallyObs(0.5, S)] * 2 + [RallyObs(0.5, N)]
    _, path = decode_match(obs, initial(ADV, "A"))
    assert [d.status for d in path[4:6]] == ["sobra", "sobra"]
    assert path[6].before.games == (1, 0) and path[6].before.server_team == "B"


def test_decode_match_drops_false_rally():
    from padel.scoring.engine import RallyObs, decode_match
    S, N = 0.99, 0.01
    obs = [RallyObs(0.9, S)] * 4 + [RallyObs(0.5, S, p_real=0.5)] + [RallyObs(0.9, N)] * 2
    _, path = decode_match(obs, initial(ADV, "A"))
    assert path[4].status in ("falso", "sobra") and path[5].before.server_team == "B"
