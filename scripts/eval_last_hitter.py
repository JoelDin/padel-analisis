"""¿De qué lado es el último golpe de cada punto? Compara el gesto (muñeca) en los últimos golpes oídos
con el jugador que terminó el punto según las etiquetas (set 1: la pareja B en el lado cercano).

uso: PADEL_MATCH=<id> uv run python scripts/eval_last_hitter.py [n]"""
import json, os, sys
import numpy as np, pandas as pd
from padel.config import MatchDir
from padel.perception.hitter import HitterDetector

md = MatchDir(os.environ['PADEL_MATCH']); m = md.match
meta = json.loads((md / 'meta.json').read_text())
R = [r for r in json.loads((md / 'labels.json').read_text())['rallies'] if r['start'] >= 62]
h = pd.read_parquet(md / 'audio_hits.parquet')
det = HitterDetector(md / 'court.json', meta)
team = {n: t for t, ns in m.teams.items() for n in ns}
rows = []
for r in R[: int(sys.argv[1]) if len(sys.argv) > 1 else None]:
    hits = h[(h.t >= r['start'] - 0.3) & (h.t <= r['end'] + 0.3)].t.to_numpy()[-3:]
    sc = [det.swing_scores(m.video, float(t)) for t in hits]
    true_near = team[r['by']] == 'B'
    rows.append({'t': r['start'], 'true_near': true_near, 'type': r['end_type'],
                 'scores': [(round(s['near'], 2), round(s['far'], 2)) for s in sc]})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_json(md / 'last_hitter.json')
