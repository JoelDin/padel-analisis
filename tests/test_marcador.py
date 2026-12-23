"""Marcador a partir de los puntos detectados, respuestas del usuario y estadísticas (sin vídeo ni modelos)."""
import json
import os
import random

import numpy as np
import pandas as pd
import pytest

from padel import config, review
from padel.config import Match, MatchDir, Rules
from padel.scoring import auto
from padel.scoring.engine import RallyObs, decode_match, initial, replay
from padel.stats import build_points, compute, games, render_txt, set_label, to_dict

GOLD, ADV = Rules(golden_point=True), Rules(golden_point=False)
TEAMS = {"A": ["Ana", "Bea"], "B": ["Cris", "Dani"]}
WON = {"A": "AAAA", "B": "BBBB"}


def _games(winners: str) -> str:
    return "".join(WON[w] for w in winners)


# ── reglas ──────────────────────────────────────────────────────────
def test_server_after_a_tiebreak_is_the_pair_that_received_first():
    s = replay(initial(GOLD, "A"), _games("AB" * 6))[-1]
    first = s.server_team
    s = replay(s, "A" * 7)[-1]
    assert s.sets == ((7, 6),) and s.server_team != first


def test_super_tiebreak_goes_to_ten_and_keeps_its_points():
    rules = Rules(final_set="super_tiebreak")
    s = replay(initial(rules), _games("A" * 6 + "B" * 6))[-1]
    assert s.super_tiebreak and not s.finished
    s = replay(s, "AB" * 9)[-1]
    assert s.points == (9, 9) and not s.finished
    s = replay(s, "AA")[-1]
    assert s.finished and s.sets[-1] == (11, 9) and s.sets_won("A") == 2
    # el tie-break de un set normal sigue siendo a 7
    assert replay(initial(rules), _games("AB" * 6) + "A" * 7)[-1].sets == ((7, 6),)


def test_deuce_again_is_the_same_score():
    s = replay(initial(ADV), "AAABBB")[-1]
    assert replay(s, "AB")[-1] == s == replay(s, "BA")[-1]


def test_golden_point_is_a_break_point():
    s = replay(initial(GOLD, "A"), "AAABBB")[-1]
    assert s.game_point_for() == "B"
    s = replay(initial(GOLD, "B"), "AAABBB")[-1]
    assert s.game_point_for() == "A"


# ── decodificador ───────────────────────────────────────────────────
def _observe(winners, rules=ADV, first="A", a_near=True, p=0.95, known=None, times=None):
    """Lo que se vería de un partido jugado así: lado y mitad del saque (sin decir quién ganó)."""
    s, obs, truth = initial(rules, first), [], []
    for w in winners:
        near = (s.server_team == "A") == (a_near != s.sides_swapped)
        obs.append(RallyObs(p_server_near=p if near else 1 - p, p_even=p if sum(s.points) % 2 == 0 else 1 - p,
                            set_range=(s.set_index, s.set_index) if times else None))
        truth.append(s)
        s = s.point(w)
    return obs, truth, s


def _random_match(seed, rules=ADV, first="A"):
    rnd, s, out = random.Random(seed), initial(rules, first), ""
    while not s.finished:
        w = rnd.choice("AAAB" if s.server_team == "A" else "ABBB")
        out, s = out + w, s.point(w)
    return out, s


def test_known_result_is_reached_without_any_answer():
    for seed in range(4):
        winners, end = _random_match(seed)
        obs, truth, _ = _observe(winners, times=True)
        _, path = decode_match(obs, initial(ADV, "A"), a_near=True, known=end.sets, complete=True, beam=256)
        assert path[-1].after.sets == end.sets
        # quién gana cada juego no se ve, pero sí en qué juego se está (cambia el sacador)
        same = sum(sum(d.before.games) == sum(t.games) and d.before.sets == t.sets for d, t in zip(path, truth))
        assert same > 0.9 * len(truth)


def test_wrong_serving_side_is_not_swallowed_as_extra_points():
    """Antes, «el juego ya había acabado» no miraba el lado del saque y podía tragarse sets enteros."""
    winners, end = _random_match(7)
    obs, _, _ = _observe(winners)
    _, path = decode_match(obs, initial(ADV, "A"), a_near=True, beam=256)
    assert sum(d.status == "sobra" for d in path) <= 2
    assert sum(len(d.after.sets) for d in path[-1:]) == len(end.sets)


def test_missing_points_at_the_end_of_a_set_do_not_spoil_the_next():
    first, second = _games("AABAABA") , _games("ABABABAA")              # del primer set (6-2) faltan los tres últimos juegos
    s, obs = initial(ADV, "A"), []
    for w in first[:-8]:
        obs.append(RallyObs(fixed_winner=w, p_real=0.999, set_range=(0, 0)))
        s = s.point(w)
    _, path0 = decode_match(obs, initial(ADV, "A"))
    obs += [RallyObs(fixed_winner=w, p_real=0.999, set_range=(1, 1)) for w in second]
    _, path = decode_match(obs, initial(ADV, "A"), known=[(6, 2), (6, 4)])
    d = path[len(path0)]
    assert d.before.sets == ((6, 2),) and d.before.games == (0, 0)
    assert path[-1].after.games == (5, 3)


def test_points_after_the_match_do_not_change_it():
    winners, end = _random_match(3)
    obs, _, _ = _observe(winners)
    for o, w in zip(obs, winners):
        o.fixed_winner = w
    obs += [RallyObs(fixed_winner="A", p_real=0.999) for _ in range(40)]
    _, path = decode_match(obs, initial(ADV, "A"), a_near=True, known=end.sets, beam=256)
    assert path[-1].after.sets == end.sets and all(d.status == "sobra" for d in path[-40:])


def test_super_tiebreak_known_as_one_nil():
    rules = Rules(final_set="super_tiebreak")
    winners = _games("A" * 6 + "B" * 6) + "A" * 10
    obs = [RallyObs(fixed_winner=w) for w in winners]
    for last in ((1, 0), (10, 0)):
        lp, path = decode_match(obs, initial(rules, "A"), known=[(6, 0), (0, 6), last], complete=True)
        assert path[-1].after.finished and lp > -10


def test_an_answered_point_is_never_dropped():
    obs = [RallyObs(fixed_winner="A", p_real=0.999, p_even=0.03) for _ in range(12)]
    _, path = decode_match(obs, initial(ADV, "A"))
    assert all(d.status != "falso" for d in path)


def test_decode_nothing():
    assert decode_match([], initial(ADV))[1] == []


# ── respuestas ──────────────────────────────────────────────────────
@pytest.fixture
def md(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    m = MatchDir("p")
    m.save_match(Match(video="x", teams=TEAMS, rules=ADV, first_server_team="A",
                       first_servers_by_set=[{"A": "Ana", "B": "Cris"}], drive={"A": "Ana", "B": "Dani"}))
    return m


def _write(md, name, data):
    (md / name).write_text(json.dumps(data))


def _detect(md, *spans):
    _write(md, "points.json", {"points": [{"start": a, "end": b, "p_serve": 0.9} for a, b in spans]})


def test_no_points_no_players_no_sound(md):
    r = auto.score_match(md)
    assert r["points"] == [] and r["missing"] == 0 and r["final"] == "0-0 0-0"
    _detect(md, (10, 20), (30, 40))
    r = auto.score_match(md)
    assert r["missing"] == 2 and len(r["points"]) == 2
    json.dumps(auto.public(r))


def test_an_answer_belongs_to_one_point(md):
    _detect(md, (10, 20), (21, 30))
    _write(md, "winners.json", {"9.50": {"winner": "A", "end": 31}, "nada": {"winner": "A"}})
    _write(md, "labels.json", {"rallies": []})
    assert sum(bool(a) for a in auto.answers(md, review.apply(md))) == 1
    _write(md, "winners.json", {})
    _write(md, "labels.json", {"rallies": [{"start": 9.5, "end": 31, "winner": "B"}, {"start": 50, "winner": "A"}]})
    assert sum(bool(a) for a in auto.answers(md, review.apply(md))) == 1


def test_splitting_an_answered_point_keeps_the_answer_in_the_last_piece(md):
    _detect(md, (10, 30), (40, 50))
    auto.put(md, "10.00", {"winner": "A", "end": 30})
    review.start_here(md, 18)
    a, b, _ = auto.answers(md, review.apply(md))
    assert a is None and b["winner"] == "A"
    auto.put(md, "10.00", {"winner": "B", "end": 18})            # responder el primero no pisa el segundo
    a, b, _ = auto.answers(md, review.apply(md))
    assert (a["winner"], b["winner"]) == ("B", "A")


def test_answers_follow_the_points_when_detected_again(md):
    _detect(md, (10, 20), (30, 40))
    auto.put(md, "10.00", {"winner": "A", "by": "Ana", "end": 20})
    _detect(md, (10.4, 20.2), (30, 40))
    auto.put(md, "10.40", {"end_type": "winner"})
    assert auto.load(md) == {"10.40": {"winner": "A", "by": "Ana", "end": 20, "end_type": "winner"}}
    _detect(md, (10.1, 20.2), (30, 40))
    auto.put(md, "10.10", None)
    assert auto.load(md) == {}


def test_orphan_answers_are_reported_not_moved(md):
    _detect(md, (10, 20))
    _write(md, "winners.json", {"50.00": {"winner": "A", "end": 60}})
    r = auto.score_match(md)
    assert r["missing"] == 1 and [o["key"] for o in r["orphans"]] == ["50.00"]


def test_deleting_a_labelled_answer(md):
    _detect(md, (10, 20))
    _write(md, "labels.json", {"rallies": [{"start": 10, "end": 20, "winner": "B"}]})
    assert auto.answers(md, review.apply(md))[0]["src"] == "etiquetas"
    auto.put(md, "10.00", None)
    assert auto.score_match(md)["missing"] == 1
    auto.put(md, "10.00", {"winner": "A"})
    assert auto.score_match(md)["missing"] == 0


def test_result_is_cached_until_a_file_changes(md, monkeypatch):
    _detect(md, (10, 20), (30, 40))
    calls = []
    real = auto._score_match
    monkeypatch.setattr(auto, "_score_match", lambda *a: calls.append(1) or real(*a))
    r = auto.score_match(md)
    r["points"][0]["winner"] = "estropeado"
    assert auto.score_match(md)["points"][0]["winner"] != "estropeado" and len(calls) == 1
    auto.put(md, "10.00", {"winner": "A"})
    assert auto.score_match(md)["missing"] == 1 and len(calls) == 2
    m = md.match
    m.first_server_team = "B"
    md.save_match(m)
    assert auto.score_match(md)["first_server"] == "B" and len(calls) == 3


def test_training_is_written_only_when_it_changes_and_may_fail(md, monkeypatch):
    from padel.events import winner as wm
    feats = pd.DataFrame({"f": np.arange(12.0)}, index=[f"{i}.00" for i in range(12)])
    near = {f"{i}.00": bool(i % 2) for i in range(12)}
    auto._keep_training(md, feats, near, False)
    p = md / "winner_train.parquet"
    first = os.stat(p).st_mtime_ns, os.stat(p).st_ino
    auto._keep_training(md, feats, near, True)
    assert (os.stat(p).st_mtime_ns, os.stat(p).st_ino) == first
    auto._keep_training(md, feats, {**near, "0.00": True}, False)            # un solo cambio: aún no
    assert (os.stat(p).st_mtime_ns, os.stat(p).st_ino) == first
    auto._keep_training(md, feats, {**near, "0.00": True}, True)
    assert os.stat(p).st_mtime_ns != first[0]
    monkeypatch.setattr(wm, "save_training", lambda *a: 1 / 0)
    auto._keep_training(md, feats, near, True)                               # no rompe nada


def test_double_fault_tells_who_was_serving(md):
    assert auto._known_server({"winner": "A", "end_type": "doble_falta"}, TEAMS) == "B"
    assert auto._known_server({"winner": "A", "server": "Bea"}, TEAMS) == "A"
    assert auto._known_server({"winner": "A"}, TEAMS) is None


def test_who_and_how_without_contradictions():
    f = lambda by, how, w: auto.who_and_how(by, how, w, TEAMS)
    assert f("Ana", None, "A") == ("Ana", "winner") and f("Ana", None, "B") == ("Ana", "error")
    assert f("Ana", "winner", "B") == ("Ana", "error") and f("Ana", "error", "A") == ("Ana", "winner")
    assert f("Ana", "doble_falta", "B") == ("Ana", "doble_falta") and f("Zoe", "smash", "A") == (None, "smash")


def test_set_range_from_set_times():
    m = Match(video="x", set_times=[(97, 1598), (1748, 3947), (4118, 5536)])
    assert [auto._set_range(m, t) for t in (98, 1597, 1748, 3000, 4118)] == [(0, 0), (0, 0), (1, 1), (1, 1), (2, 2)]
    assert auto._set_range(Match(video="x"), 50) == (0, None)
    assert auto._set_range(Match(video="x", set_times=[(97, None)]), 500) == (0, None)
    assert auto._set_range(Match(video="x", set_times=[(97, 1000)]), 1500) == (1, None)


def test_server_names_also_in_the_tiebreak(md):
    winners = _games("AB" * 6) + "ABABAAAAA"
    _detect(md, *[(10 * i + 5, 10 * i + 12) for i in range(len(winners))])
    _write(md, "winners.json", {f"{10 * i + 5:.2f}": {"winner": w, "end": 10 * i + 12} for i, w in enumerate(winners)})
    r = auto.score_match(md)
    assert r["final"].startswith("[7-6]")
    names = [p.server for p in auto.stats_points(r, md.match)]
    assert names[:16:4] == ["Ana", "Cris", "Bea", "Dani"]
    assert names[48:55] == ["Ana", "Cris", "Cris", "Bea", "Bea", "Dani", "Dani"]


def test_drive_of_old_matches_is_not_lost():
    m = Match(video="x", teams=TEAMS, drive={"A": "Ana"}, first_servers_by_set=[{"A": "Bea"}, {"A": "Quien"}])
    f = auto.filled_match({}, m)
    assert f.drive == {"A": "Ana"} and f.first_servers_by_set == [{"A": "Bea"}, {}]


# ── puntos dudosos ──────────────────────────────────────────────────
def _review(md, data):
    _write(md, "review.json", data)
    return [(round(a, 2), round(b, 2)) for a, b in review.apply(md)]


def test_review_odd_marks_never_lose_a_point(md):
    _detect(md, (10, 20))
    assert _review(md, {"10.00": {"verdict": "ok", "start": 22}}) == [(22, 32)]             # empieza tras el final detectado
    assert _review(md, {"10.00": {"verdict": "ok", "end": 9}}) == [(0, 9)]
    assert _review(md, {"10.00": {"verdict": "ok", "start": 18, "end": 12}}) == [(12, 18)]  # al revés
    assert _review(md, {"10.00": {"verdict": "ok", "start": 15, "end": 15.2}}) == [(10, 20)]
    assert _review(md, {"10.00": {"verdict": "ok", "splits": [5, 99, 15, 15], "ends": [None, 14]}}) == [(10, 14), (15, 20)]
    assert _review(md, {"10.00": {"verdict": "ok", "start": None, "splits": None}}) == [(10, 20)]
    assert _review(md, {"zz": {"verdict": "no"}, "+zz": {}, "+30.00": {}}) == [(10, 20), (30, 40)]


def test_review_answer_is_not_shared_after_detecting_again(md):
    cut = {"10.00": {"verdict": "ok", "start": 10.5, "end": 29, "splits": [20], "orig_end": 30}}
    _detect(md, (10.3, 19.5), (20.3, 30))
    assert _review(md, cut) == [(10.5, 20), (20, 29)]
    _detect(md, (80, 90))                                       # ya no se detecta: vale lo que marcó a mano
    assert _review(md, cut) == [(10.5, 20), (20, 29), (80, 90)]
    assert [d["key"] for d in review.doubts(md) if d["answer"]] == ["10.00"]


def test_review_no_is_kept_only_for_what_was_rejected(md):
    no = {"10.00": {"verdict": "no", "orig_end": 14}}
    _detect(md, (10.2, 14.1))
    assert _review(md, no) == []
    _detect(md, (10.2, 40))                                     # ahora forma parte de un punto largo
    assert _review(md, no) == [(10.2, 40)]


def test_review_put_replaces_and_deletes_the_old_key(md):
    _detect(md, (10, 20))
    review.put(md, "10.00", {"verdict": "ok", "end": 18})
    _detect(md, (10.4, 20.5))
    review.put(md, "10.40", {"verdict": "ok", "end": 17})
    assert review.load(md) == {"10.40": {"verdict": "ok", "end": 17, "orig_end": 20.5}}
    _detect(md, (10.1, 20.5))
    review.put(md, "10.10", None)
    assert review.load(md) == {}


def test_added_point_does_not_eat_the_next_one(md):
    _detect(md, (10, 20), (35, 45))
    k = review.start_here(md, 30.0)
    assert k == "+30.00" and _review(md, review.load(md)) == [(10, 20), (30, 35), (35, 45)]
    _detect(md, (10, 20), (29.8, 34), (35, 45))                  # ahora sí se detecta: no sale dos veces
    assert _review(md, review.load(md)) == [(10, 20), (29.8, 34), (35, 45)]


def test_doubts_outside_the_sets_do_not_count(md):
    m = md.match
    m.set_times = [(100, 200)]
    m.start_time = 100
    md.save_match(m)
    _detect(md, (10, 11), (120, 121), (300, 301))
    assert [d["start"] for d in review.doubts(md)] == [120]
    assert _review(md, {"10.00": {"verdict": "ok", "start": 99.8, "end": 110}}) == [(99.8, 110), (120, 121)]


# ── estadísticas ────────────────────────────────────────────────────
def _stats(n=260, seed=1, teams=TEAMS, rules=ADV, noted=True):
    rnd, m = random.Random(seed), Match(video="x", teams=teams, rules=rules, drive={"A": teams["A"][0], "B": teams["B"][1]})
    ral = []
    for i in range(n):
        w = rnd.choice("AB")
        how = rnd.choice(["winner", "smash", "error", "no_forzado", "forzado", "doble_falta", None]) if noted else None
        by = None if how is None else rnd.choice(teams[w if how in ("winner", "smash") else "BA"["AB".index(w)]])
        ral.append(dict(start=60.0 * i, end=60 * i + rnd.uniform(2, 40), winner=w, by=by, end_type=how))
    return build_points(ral, m), m


@pytest.mark.parametrize("seed", range(4))
def test_totals_add_up(seed):
    P, m = _stats(seed=seed)
    r = compute(P, m)
    T, pl = r["teams"], r["players"]
    n = sum(p.counts for p in P)
    assert T["A"]["puntos"] + T["B"]["puntos"] == n
    for t, o in ("AB", "BA"):
        assert T[t]["puntos_saque"] + T[t]["puntos_resto"] == n
        assert T[t]["ganados_saque"] + T[t]["ganados_resto"] == T[t]["puntos"]
        assert sum(T[t][k] for k in ("por_winner", "por_no_forzado", "por_forzado", "por_doble_falta", "por_sin_apuntar")) == T[t]["puntos"]
        assert T[t]["breaks"] == T[o]["juegos_saque"] - T[o]["juegos_saque_ganados"]
    counted = [p for p in P if p.counts]
    won = [g.winner for g in games(P) if g.done]
    final = counted[-1].after
    assert (won.count("A"), won.count("B")) == tuple(sum(s[i] for s in final.sets) + final.games[i] for i in (0, 1))
    assert sum(c["winner"] for c in pl.values()) == sum(p.end_type in ("winner", "smash") for p in P)


def test_repeated_and_empty_names():
    teams = {"A": ["Leo", "Ana"], "B": ["Leo", "Leo"]}
    P, m = _stats(teams=teams)
    r = compute(P, m)
    assert r["match"].teams == {"A": ["Leo (A)", "Ana"], "B": ["Leo 1 (B)", "Leo 2 (B)"]}
    assert sum(r["players"][n]["winner"] for n in ("Leo (A)", "Ana")) == sum(p.end_type in ("winner", "smash") and p.winner == "A" for p in P)
    r = compute([], Match(video="x", teams={"A": ["", " "], "B": ["Eva"]}))
    assert r["match"].teams == {"A": ["A1", "A2"], "B": ["Eva", "B2"]}


def test_txt_and_dict_for_any_match():
    for P, m in (_stats(), _stats(3), _stats(noted=False), (_stats(3)[0][:0], _stats(3)[1])):
        r = compute(P, m)
        assert "JUEGO A JUEGO" in render_txt(r, m, "título")
        d = json.loads(json.dumps(to_dict(r, m, P), allow_nan=False))
        n = sum(p.counts for p in P)
        assert d["summary"]["points"] == n == len(d["momentum"]) == sum(s["points"] for s in d["sets"])
        for scope, rows in (("player", d["players"]), ("team", d["teams"].values())):
            for x in d["metrics"]:
                if x["scope"] == scope:
                    assert x["label"] and x["help"]
                    assert all(isinstance(row[x["key"]], int if x["fmt"] == "int" else dict) for row in rows)


def test_first_serves_are_not_invented():
    P, m = _stats()
    for p in P:
        p.first_fault = None
    r = compute(P, m)
    assert "Primeros saques" not in render_txt(r, m, "x")
    assert "first_in" not in {x["key"] for x in to_dict(r, m, P)["metrics"]}


def test_game_closed_early_is_counted():
    m = Match(video="x", teams=TEAMS, rules=ADV)
    ral = [dict(start=i, end=i + 1, winner=w, server=s) for i, (w, s) in
           enumerate([("A", "Ana")] * 3 + [("B", "Ana")] + [("B", "Cris")] * 2)]
    P = build_points(ral, m)
    g = games(P)
    assert [(x.done, x.winner, x.result) for x in g] == [(True, "A", "1-0"), (False, None, "sin terminar")]
    assert compute(P, m)["teams"]["A"]["juegos_saque_ganados"] == 1


def test_set_label():
    P, _ = _stats()
    assert set_label(P) == "Partido" and set_label(P[:5]) == "Set 1" and set_label([]) == "Partido"


def test_pdf_for_any_match(tmp_path):
    from padel.report_pdf import build_pdf
    long = {"A": ["Maximiliano <Fernández> & Cía", "Bruno"], "B": ["Bartolomé García-Peña de la Vega", "Bruno"]}
    for i, (P, m) in enumerate((_stats(), _stats(2), _stats(noted=False), _stats(teams=long))):
        out = tmp_path / f"{i}.pdf"
        build_pdf(compute(P, m), m, out, "20261031_x", set_label(P))
        assert out.read_bytes().startswith(b"%PDF")
    with pytest.raises(ValueError, match="ningún punto"):
        build_pdf(compute([], m), m, tmp_path / "no.pdf", "x")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0.pdf", "1.pdf", "2.pdf", "3.pdf"]
