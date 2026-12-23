"""Evalúa la detección de puntos (solo audio vs audio+jugadores) contra las etiquetas del set 1.

Se entrena con una mitad del set y se mide con la otra, en los dos sentidos.

uso: PADEL_MATCH=<id> uv run python scripts/eval_rallies.py
"""
import json, os, sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from padel.events.features import grid, audio_features, player_frames, player_features, labels_on_grid
from padel.events.rallies import segment, evaluate
from padel.config import MatchDir
D=str(MatchDir(os.environ['PADEL_MATCH']).root)
L=[(r['start'],r['end']) for r in json.load(open(D+'/labels.json'))['rallies'] if r['start']>=62]
h=pd.read_parquet(D+'/audio_hits.parquet'); pl=pd.read_parquet(D+'/players.parquet')
t=grid(2345.0); t=t[t>=60]
pf=player_frames(pl[pl.t<2350])
XA=audio_features(t,h); XP=player_features(t,pf)
y=labels_on_grid(t,L); MID=1200
for feats,X in {'audio':XA,'audio+jugadores':pd.concat([XA,XP],axis=1)}.items():
  tot=[]
  for name,(trm,tem) in {'2ª mitad':(t<MID,t>=MID),'1ª mitad':(t>=MID,t<MID)}.items():
    clf=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15).fit(X[trm],y[trm])
    pr=clf.predict_proba(X[tem])[:,1]
    truth=[x for x in L if (x[0]>=MID)==(name=='2ª mitad')]
    sg=segment(t[tem],pr,h)
    e=evaluate(sg,truth); tot.append(e)
    print(f"{feats:16s} test {name}: detectados {e['tp']}/{e['n_true']}  falsos {e['n_pred']-e['tp']}  inicio±{e['start_abs_med']:.2f}s fin±{e['end_abs_med']:.2f}s")
    if feats!='audio': print('   fallados', [(round(a),round(b-a,1)) for a,b in e['missed']], 'falsos', [(round(a),round(b-a,1)) for a,b in e['false']])
  tp=sum(e['tp'] for e in tot); nt=sum(e['n_true'] for e in tot); npred=sum(e['n_pred'] for e in tot)
  print(f"  TOTAL {feats}: recall {tp/nt:.3f} precision {tp/npred:.3f}")
