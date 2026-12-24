"""Quién es quién: los 4 jugadores reconocidos por el color de la ropa.

En cada punto se miran dos fotogramas (justo antes del saque y a mitad del punto) y de cada jugador en
pista se guarda el color de la camiseta, las mangas, el pantalón y las zapatillas (histogramas en HSV) y una miniatura. Como se sabe
en qué lado está cada pareja (el marcador lleva la cuenta de los cambios de lado), basta con separar en
dos a los jugadores de cada pareja: los dos de una pareja que salen en el mismo fotograma son, por
fuerza, uno de cada grupo.

El usuario dice una vez cómo se llama cada grupo (pestaña Partido, viendo las miniaturas); se guarda el
color medio de cada nombre, así que si se vuelve a calcular los grupos se reconocen igual.

Con eso se sabe:
- quién saca cada punto (el más retrasado del lado que saca, justo antes del golpe);
- quién juega de derecha en cada set (el que está más tiempo en la mitad derecha de su campo).

data/<id>/identity/crops.parquet   una fila por jugador visto: t, punto, lado, sacador, x, y, rasgos
data/<id>/identity/thumbs/<i>.jpg  miniaturas
data/<id>/identity/names.json      {"A": {"Ana": [rasgos medios], ...}, "B": {...}}
"""

import json
import os
import shutil
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from padel.config import MatchDir, write_atomic
from padel.perception.tables import empty, read_players, write_parquet
from padel.video import proxy_size_of

H_BINS, S_BINS, V_BINS = 12, 4, 4
THUMB_H = 96
FFMPEGS = 4          # fotogramas que se sacan a la vez (cada uno es un ffmpeg de un hilo)
CROP_COLS = {"i": "int64", "t": "float64", "key": "object", "when": "object", "near": "bool", "server": "bool",
             "x": "float64", "y": "float64", "f": "object"}


def _frame(md: MatchDir, t: float, size: tuple[int, int]) -> np.ndarray | None:
    w, h = size
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", "-threads", "1", "-ss", f"{t:.3f}", "-i", str(md / "proxy.mp4"),
                          "-frames:v", "1", "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3) if len(raw) == w * h * 3 else None


def _hist(hsv: np.ndarray) -> np.ndarray:
    """Histograma de color de una zona: tono (pesado por saturación) + saturación + brillo, normalizado."""
    if hsv.size == 0:
        return np.zeros(H_BINS + S_BINS + V_BINS, np.float32)
    h, s, v = hsv[..., 0].ravel(), hsv[..., 1].ravel() / 255.0, hsv[..., 2].ravel()
    hh = np.bincount((h.astype(int) * H_BINS // 180).clip(0, H_BINS - 1), weights=s, minlength=H_BINS)
    ss = np.bincount((s * S_BINS).astype(int).clip(0, S_BINS - 1), minlength=S_BINS)
    vv = np.bincount((v.astype(int) * V_BINS // 256).clip(0, V_BINS - 1), minlength=V_BINS)
    out = np.r_[hh / max(hh.sum(), 1e-6) * 2, ss / max(ss.sum(), 1), vv / max(vv.sum(), 1)]
    return out.astype(np.float32)


# zonas de la caja de la persona (fracción del alto; fracción del ancho que se recorta a cada lado)
ZONES = [(0.2, 0.5, 0.25),    # camiseta, centro
         (0.18, 0.5, 0.0),    # camiseta con mangas y brazos
         (0.5, 0.68, 0.25),   # pantalón
         (0.9, 1.0, 0.0)]     # zapatillas (las hay de colores muy distintos aunque la ropa se parezca)


def features(hsv: np.ndarray, box) -> np.ndarray | None:
    """Rasgos de la ropa de una persona: un histograma de color por zona (camiseta, mangas, pantalón, zapatillas)."""
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = x2 - x1, y2 - y1
    if h < 20:
        return None

    def zone(a, b, m):
        ya, yb = int(y1 + a * h), int(y1 + b * h)
        xa, xb = int(x1 + m * w), int(x2 - m * w)
        return hsv[max(0, ya):max(0, yb), max(0, xa):max(0, xb)]
    return np.concatenate([_hist(zone(*z)) for z in ZONES])


def _in_order(fn, jobs):
    """fn(x) de cada trabajo en varios hilos, en orden y sin adelantarse más de unos pocos (cada fotograma ocupa)."""
    with ThreadPoolExecutor(FFMPEGS) as ex:
        wait: deque = deque()
        for x in jobs:
            wait.append((x, ex.submit(fn, x)))
            if len(wait) >= 2 * FFMPEGS:
                j, f = wait.popleft()
                yield j, f.result()
        while wait:
            j, f = wait.popleft()
            yield j, f.result()


def collect(md: MatchDir, points: list[dict]) -> pd.DataFrame:
    """Rasgos y miniaturas de los jugadores en cada punto. `points`: [{key, start, end, t_serve, serve_near}].
    Lo anterior solo se sustituye cuando está todo hecho."""
    if not (md / "proxy.mp4").exists():
        raise FileNotFoundError("falta el vídeo reducido (proxy.mp4): vuelve a preparar el vídeo")
    players = read_players(md / "players.parquet")
    players = players[(players.conf > 0.3) & players.cx.between(-1.5, 11.5) & players.cy.between(-4, 24)]
    jobs = []
    for p in points:
        for when, t in (("saque", p["t_serve"] - 0.3), ("medio", (p["start"] + p["end"]) / 2)):
            w = players[(players.t - t).abs() < 0.1]
            if len(w):
                tt = float(w.t.iloc[(w.t - t).abs().argmin()])
                jobs.append((p, when, tt, w[w.t == tt]))
    d = md / "identity"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".thumbs.{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    rows, seen, size = [], 0, proxy_size_of(md)
    try:
        for (p, when, tt, w), img in _in_order(lambda j: _frame(md, j[2], size), jobs):
            if img is None:
                continue
            seen += 1
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            server = None
            if when == "saque":                 # el sacador: el más retrasado del lado que saca
                side = w[w.cy <= 10] if p["serve_near"] else w[w.cy > 10]
                if len(side):
                    server = side.cy.idxmin() if p["serve_near"] else side.cy.idxmax()
            for i, r in w.iterrows():
                f = features(hsv, (r.x1, r.y1, r.x2, r.y2))
                if f is None:
                    continue
                n = len(rows)
                x1, y1, x2, y2 = (int(max(0, v)) for v in (r.x1, r.y1, r.x2, r.y2))
                crop = img[y1:y2, x1:x2]
                if crop.size:
                    cv2.imwrite(str(tmp / f"{n}.jpg"),
                                cv2.resize(crop, (max(1, int(crop.shape[1] * THUMB_H / crop.shape[0])), THUMB_H)))
                rows.append({"i": n, "t": tt, "key": p["key"], "when": when, "near": bool(r.cy <= 10),
                             "server": i == server, "x": float(r.cx), "y": float(r.cy), "f": f.tolist()})
        if jobs and not seen:
            raise RuntimeError("no se ha podido sacar ninguna imagen del vídeo reducido (proxy.mp4): vuelve a preparar el vídeo")
        if seen < 0.8 * len(jobs):
            raise RuntimeError(f"solo se han podido sacar {seen} de {len(jobs)} imágenes: el vídeo reducido (proxy.mp4) está "
                               "cortado o dañado. Vuelve a preparar el vídeo")
        df = pd.DataFrame(rows) if rows else empty(CROP_COLS)
        shutil.rmtree(d / "thumbs", ignore_errors=True)
        tmp.replace(d / "thumbs")
        write_parquet(df, d / "crops.parquet")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return df


def load_crops(md: MatchDir) -> pd.DataFrame | None:
    """Lo recogido por `collect`, o None si no se ha hecho o el fichero está dañado (hay que repetirlo)."""
    p = md / "identity" / "crops.parquet"
    if not p.exists():
        return None
    try:
        df = pd.read_parquet(p)
    except Exception:
        return None
    return df if set(CROP_COLS) <= set(df.columns) else None


def load_names(md: MatchDir) -> dict:
    p = md / "identity" / "names.json"
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except ValueError:
        return {}


def _mean(df: pd.DataFrame) -> np.ndarray:
    return np.stack(df.f.to_numpy()).mean(0)


def analyse(md: MatchDir, rows: list[dict]) -> dict | None:
    """Quién es quién en cada set, a partir del marcador decodificado (`rows`: puntos de score_match, con
    el estado `_d` de cada uno).

    Dentro de un set, los dos de una pareja se turnan el saque juego a juego: los saques de sus juegos
    1º, 3º, 5º… son de uno y los de 2º, 4º… del otro. Así salen dos grupos por pareja y set sin tener que
    distinguir la ropa; la ropa (color medio de cada grupo) solo sirve para ponerles nombre: el que dijo
    el usuario una vez, reconocido en todos los sets.

    Devuelve {"sets": {set: {pareja: {"groups": [[miniaturas], [miniaturas]], "first": nombre | None,
    "drive": nombre | None}}}, "named": bool}."""
    df = load_crops(md)
    if df is None or not len(df):
        return None
    by_key = {r["key"]: r for r in rows if r["status"] != "falso"}
    df = df[df.key.isin(by_key)].copy()
    a_near = df.key.map(lambda k: by_key[k]["a_near"])
    df["team"] = np.where(df.near == a_near, "A", "B")
    df["set"] = df.key.map(lambda k: by_key[k]["_d"].before.set_index)
    names = load_names(md)
    out = {}
    for (st, team), g in df.groupby(["set", "team"]):
        srv = g[g.server & g.key.map(lambda k: by_key[k]["_d"].before.server_team == team
                                     and not by_key[k]["_d"].before.tiebreak)]
        games = list(dict.fromkeys(srv.key.map(lambda k: by_key[k]["_d"].before.games)))
        if len(games) < 2:
            continue
        par = srv.key.map(lambda k: games.index(by_key[k]["_d"].before.games) % 2).to_numpy()
        groups = [srv[par == k] for k in (0, 1)]
        if any(not len(x) for x in groups):
            continue
        means = [_mean(x) for x in groups]
        info = {"groups": [x.i.head(6).tolist() for x in groups], "first": None, "drive": None,
                "means": [m.tolist() for m in means]}
        known = names.get(team, {})
        if len(known) == 2:
            (n0, c0), (n1, c1) = [(n, np.asarray(c)) for n, c in known.items()]
            straight = np.linalg.norm(means[0] - c0) + np.linalg.norm(means[1] - c1)
            swapped = np.linalg.norm(means[0] - c1) + np.linalg.norm(means[1] - c0)
            order = (n0, n1) if straight <= swapped else (n1, n0)
            info["first"] = order[0]
            # derecha: cada vez que se ve a la pareja, cada uno al grupo de color más parecido
            # (los dos de un mismo fotograma, uno a cada grupo); gana el que más está en la mitad derecha
            right = {order[0]: [], order[1]: []}
            for _, fr in g.groupby("t"):
                F = np.stack(fr.f.to_numpy())
                d = np.linalg.norm(F[:, None] - np.stack(means)[None], axis=2)
                if len(fr) == 2:
                    lab = (0, 1) if d[0, 0] + d[1, 1] <= d[0, 1] + d[1, 0] else (1, 0)
                else:
                    lab = d.argmin(1)
                for (_, r), k in zip(fr.iterrows(), lab):
                    right[order[k]].append(r.x > 5 if r.near else r.x < 5)
            share = {n: np.mean(v) for n, v in right.items() if v}
            if len(share) == 2:
                info["drive"] = max(share, key=share.get)
        out.setdefault(int(st), {})[team] = info
    return {"sets": out, "named": all(len(names.get(t, {})) == 2 for t in ("A", "B"))}


def save_names(md: MatchDir, ana: dict, chosen: dict[str, list[str]]) -> None:
    """`chosen`: {"A": [nombre del grupo 0, nombre del grupo 1], "B": [...]}, con los grupos del primer set
    en que aparece cada pareja → color medio de cada nombre."""
    if not ana or not ana.get("sets"):
        raise ValueError("aún no se ha podido separar a los jugadores de cada pareja: no hay a quién poner nombre")
    out = load_names(md)
    for team, names in chosen.items():
        st = next((s for s in sorted(ana["sets"]) if team in ana["sets"][s]), None)
        if st is None or len(set(names)) != 2:
            continue
        means = ana["sets"][st][team]["means"]
        out[team] = {names[0]: means[0], names[1]: means[1]}
    (md / "identity").mkdir(exist_ok=True)
    write_atomic(md / "identity" / "names.json", json.dumps(out))
