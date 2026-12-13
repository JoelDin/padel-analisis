"""Evalúa el marcador automático contra el marcador etiquetado del set 1.

Simula las observaciones: sacador (con el acierto del detector por formación) y ganador del punto
con distintos aciertos, y mide cuántos marcadores salen bien tras la decodificación tolerante a errores.

uso: PADEL_MATCH=<id> uv run python scripts/eval_score.py
"""
import os, random, sys
from padel.config import MatchDir
from padel.scoring.engine import RallyObs, decode_with_confidence, decode_match, initial
from padel.stats import build_points
import json

md = MatchDir(os.environ['PADEL_MATCH']); m = md.match
pts = build_points(json.loads((md / 'labels.json').read_text())['rallies'], m)
start = initial(m.rules, m.first_server_team)
target = tuple(m.known_result[0])
end_bonus = lambda s: 0.0 if (s.sets[:1] == (target,)) else -30.0
truth = [str(p.after) if p.counts else 'sobra' for p in pts]


def run(acc: float, seed: int, server_acc: float = 0.99, use_end=True):
    rnd = random.Random(seed)
    obs = []
    for p in pts:
        srv = p.before.server_team if p.counts else ('A' if p.server in m.teams['A'] else 'B')
        right = rnd.random() < acc
        pw = acc if (p.winner == 'A') == right else 1 - acc
        obs.append(RallyObs(p_a_wins=pw, p_server_a=server_acc if srv == 'A' else 1 - server_acc))
    _, path = decode_match(obs, start, end_bonus if use_end else None)
    got = [str(d.after) if d.status != 'sobra' else 'sobra' for d in path]
    return sum(a == b for a, b in zip(got, truth)), path


for acc in ():
    res = [run(acc, s)[0] for s in range(5)]
    res2 = [run(acc, s, use_end=False)[0] for s in range(5)]
    print(f"acierto ganador {acc:.1f}: marcador correcto {sum(res)/5:.1f}/{len(pts)} (sin resultado final {sum(res2)/5:.1f})")

ok, path = run(0.999, 0)
print('acierto 1.0:', ok)
for p, d, tr in zip(pts, path, truth):
    g = str(d.after) if d.status != 'sobra' else 'sobra'
    if g != tr:
        print(f"  {p.start:7.1f} verdad {tr:22s} decod {g:22s} {d.status} estado_etiqueta {p.status}")
