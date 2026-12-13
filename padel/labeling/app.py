"""Web local del partido: estado del análisis, pista, datos del partido, bola y puntos dudosos.
`padel analizar` la abre sola; `padel label` solo la sirve → http://localhost:PORT"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse

from padel import court as courtlib, pipeline, review
from padel.config import MatchDir, Rules
from padel.court import COURT_POINTS
from padel.scoring.engine import PlayedPoint, initial, replay_played
from padel.video import proxy_size_of

STATIC = Path(__file__).parent / "static"
app = FastAPI()


def _md(mid: str) -> MatchDir:
    md = MatchDir(mid)
    if not (md / "match.json").exists():
        raise HTTPException(404, f"partido {mid} no existe")
    return md


def _read_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def _write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    tmp.replace(path)


@app.get("/", response_class=HTMLResponse)
def index():
    items = "".join(f'<li><a href="/m/{m.id}">{m.id}</a></li>' for m in MatchDir.all())
    return (f"<!doctype html><meta charset=utf-8><title>Partidos de pádel</title>"
            f"<style>body{{font:15px system-ui;background:#111;color:#eee;padding:20px}}a{{color:#f5d90a}}</style>"
            f"<h1>Partidos</h1><ul>{items}</ul>")


@app.get("/m/{mid}", response_class=HTMLResponse)
def panel(mid: str):
    _md(mid)
    return (STATIC / "panel.html").read_text()


@app.get("/m/{mid}/etiquetar", response_class=HTMLResponse)
def page(mid: str):
    _md(mid)
    return (STATIC / "label.html").read_text()


# ── panel del partido ───────────────────────────────────────────────
@app.get("/m/{mid}/status")
def get_status(mid: str):
    md = _md(mid)
    st = pipeline.status(md)
    st["video_out"] = str(pipeline.output_video(md))
    st["has"] = {k: (md / f).exists() for k, f in
                 [("court", "court.json"), ("players", "players.parquet"), ("points", "points.json"),
                  ("background", "background.jpg")]}
    st["doubts"] = sum(1 for d in review.doubts(md) if not d["answer"])
    L = _read_json(md / "ball" / "labels.json", {})
    clips = _read_json(md / "ball" / "clips.json", [])
    st["ball"] = {"clips": len(clips), "frames": sum(len(v) for v in L.values()),
                  "done_clips": sum(1 for c in clips if len(L.get(c["id"], {})) >= c["n"])}
    return st


@app.post("/m/{mid}/run")
async def run_steps(mid: str, request: Request):
    body = await request.json()
    ok = pipeline.start(_md(mid), body.get("steps"), bool(body.get("redo")))
    if not ok:
        raise HTTPException(409, "ya hay un proceso en marcha para este partido")
    return {"ok": True}


@app.get("/m/{mid}/background.jpg")
def background_img(mid: str):
    md = _md(mid)
    courtlib.background(md)
    return FileResponse(md / "background.jpg", media_type="image/jpeg")


@app.get("/m/{mid}/court")
def get_court(mid: str):
    md = _md(mid)
    c = _read_json(md / "court.json", None)
    if c:
        # lo que falte (todo, o los puntos en alto) se propone desde la calibración actual para ajustarlo
        P = c.get("P") or courtlib.camera_from_H(c["H_img_to_court"], proxy_size_of(md))
        auto = courtlib.points_from_H(c["H_img_to_court"], None if P is None else np.asarray(P), proxy_size_of(md))
        have = c.get("points") or {}
        if not have:
            have = {k: v for k, v in auto.items() if k in courtlib.COURT_POINTS}
        if not any(k in courtlib.HEIGHT_POINTS for k in have):
            have = {**have, **{k: v for k, v in auto.items() if k in courtlib.HEIGHT_POINTS}}
            c["height_auto"] = True
        c["points"] = have
    return {"court": c, "court_points": COURT_POINTS, "height_points": courtlib.HEIGHT_POINTS, "walls": courtlib.WALLS,
            "size": proxy_size_of(md)}


@app.get("/m/{mid}/match")
def get_match(mid: str):
    return json.loads((_md(mid) / "match.json").read_text())


@app.put("/m/{mid}/match")
async def put_match(mid: str, request: Request):
    md = _md(mid)
    m = md.match
    body = await request.json()
    m.teams = body["teams"]
    m.rules = Rules(**{**m.rules.model_dump(), **body["rules"]})
    m.known_result = [tuple(s) for s in body["known_result"]] if body.get("known_result") else None
    m.first_server_team = body.get("first_server_team") or None
    m.drive_by_set = body.get("drive_by_set", [])
    m.drive = m.drive_by_set[0] if m.drive_by_set else {}
    m.first_servers_by_set = body.get("first_servers_by_set", m.first_servers_by_set)
    m.set_times = [tuple(t) for t in body.get("set_times", [])]
    if m.set_times and m.set_times[0][0] is not None:
        m.start_time = m.set_times[0][0]
    md.save_match(m)
    return json.loads((md / "match.json").read_text())


@app.get("/m/{mid}/timeline")
def timeline(mid: str):
    """Lo que se dibuja en la barra del reproductor: archivos, sets y puntos (con las respuestas aplicadas)."""
    md = _md(mid)
    meta = _read_json(md / "meta.json", {})
    return {"duration": meta.get("duration"), "fps": meta.get("fps"), "parts": meta.get("parts", []),
            "set_times": md.match.set_times, "n_sets": max(3, len(md.match.known_result or [])),
            "points": [[round(a, 2), round(b, 2)] for a, b in review.apply(md)]}


@app.put("/m/{mid}/set_time")
async def put_set_time(mid: str, request: Request):
    """{"set": 1.., "edge": "start"|"end", "t": segundos | null} desde el reproductor del partido."""
    md = _md(mid)
    m = md.match
    b = await request.json()
    i, k = int(b["set"]) - 1, 0 if b["edge"] == "start" else 1
    times = [list(x) for x in m.set_times] + [[None, None] for _ in range(max(0, i + 1 - len(m.set_times)))]
    times[i][k] = b["t"]
    while times and times[-1] == [None, None]:
        times.pop()
    m.set_times = [tuple(x) for x in times]
    if i == 0 and k == 0 and b["t"] is not None:
        m.start_time = b["t"]
    md.save_match(m)
    return {"set_times": m.set_times}


@app.get("/m/{mid}/doubts")
def get_doubts(mid: str):
    return review.doubts(_md(mid))


@app.post("/m/{mid}/review/add")
async def add_point(mid: str, request: Request):
    """Aquí empieza un punto: parte el punto detectado que lo contiene o añade uno que no se detectó."""
    t = round(float((await request.json())["t"]), 2)
    return {"key": review.start_here(_md(mid), t)}


@app.put("/m/{mid}/review/{key}")
async def put_review(mid: str, key: str, request: Request):
    md = _md(mid)
    data = review.load(md)
    ans = await request.json()
    if ans is None:
        data.pop(key, None)
    else:
        pts = {review.key(p): p for p in review.detected(md)}
        if key in pts:
            ans["orig_end"] = pts[key]["end"]
        if key.startswith(review.ADDED) and key in data:     # el tramo propuesto al añadirlo no se pierde
            ans = {**{k: data[key][k] for k in ("added", "t0", "t1")}, **ans}
        data[key] = ans
    review.save(md, data)
    return {"ok": True}


# ── quién ganó cada punto ───────────────────────────────────────────
@app.get("/m/{mid}/winners")
def get_winners(mid: str):
    """Los puntos con el marcador que mejor encaja con tus respuestas (y lo que falta por responder)."""
    from padel.scoring import auto

    md = _md(mid)
    try:
        res = auto.public(auto.score_match(md))
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(409, str(e))
    return {**res, "teams": md.match.teams, "fps": _read_json(md / "meta.json", {}).get("fps", 30)}


@app.get("/m/{mid}/identity")
def get_identity(mid: str):
    """Fotos de los dos jugadores de cada pareja (separados por los turnos de saque) y lo reconocido por set."""
    from padel.scoring import auto

    md = _md(mid)
    try:
        res = auto.public(auto.score_match(md))
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(409, str(e))
    from padel.perception.identity import load_names

    return {"identity": res["identity"], "teams": md.match.teams, "names": {t: list(v) for t, v in load_names(md).items()}}


@app.put("/m/{mid}/identity")
async def put_identity(mid: str, request: Request):
    """{"A": [nombre del grupo 0, nombre del grupo 1], "B": [...]}"""
    from padel.perception import identity
    from padel.scoring import auto

    md = _md(mid)
    identity.save_names(md, auto.score_match(md)["identity"], await request.json())
    return get_identity(mid)


@app.get("/m/{mid}/identity/thumb/{i}")
def identity_thumb(mid: str, i: int):
    f = _md(mid) / "identity" / "thumbs" / f"{i}.jpg"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.put("/m/{mid}/winner/{key}")
async def put_winner(mid: str, key: str, request: Request):
    """{"winner": "A"|"B", "by": nombre, "end_type": ..., "end": s} (se mezcla con lo que ya hubiera) o null."""
    from padel.scoring import auto

    md = _md(mid)
    data = auto.load(md)
    body = await request.json()
    if body is None:
        data.pop(key, None)
    else:
        data[key] = {k: v for k, v in {**data.get(key, {}), **body}.items() if v is not None}
    auto.save(md, data)
    return {"ok": True}


@app.get("/m/{mid}/video")
def video(mid: str):
    return FileResponse(_md(mid) / "proxy.mp4", media_type="video/mp4")


@app.get("/m/{mid}/info")
def info(mid: str):
    md = _md(mid)
    hits = pd.read_parquet(md / "audio_hits.parquet") if (md / "audio_hits.parquet").exists() else None
    return {
        "match": json.loads((md / "match.json").read_text()),
        "meta": _read_json(md / "meta.json", {}),
        "hits": [] if hits is None else hits[["t", "z"]].round(3).values.tolist(),
        "court_points": COURT_POINTS,
        "court": _read_json(md / "court.json", None),
    }


@app.get("/m/{mid}/labels")
def get_labels(mid: str):
    return _read_json(_md(mid) / "labels.json", {"rallies": []})


@app.put("/m/{mid}/labels")
async def put_labels(mid: str, request: Request):
    md = _md(mid)
    data = await request.json()
    data["rallies"].sort(key=lambda r: r["start"])
    _write_json(md / "labels.json", data)
    return score(mid)


@app.get("/m/{mid}/score")
def score(mid: str):
    """Marcador tras cada punto etiquetado, según las reglas del partido (hasta el primer punto sin ganador)."""
    md = _md(mid)
    match = md.match
    rallies = _read_json(md / "labels.json", {"rallies": []})["rallies"]
    team_of = {n: t for t, names in match.teams.items() for n in names}
    scoring = []
    for r in rallies:
        if r["start"] < match.start_time or any(a <= r["start"] < b for a, b in match.non_scoring):
            continue
        if r.get("winner") not in ("A", "B"):
            break
        scoring.append(r)
    start = initial(match.rules, match.first_server_team or "A")
    played = replay_played(start, [PlayedPoint(r["winner"], team_of.get(r.get("server")), bool(r.get("game_ended")))
                                   for r in scoring])
    # marcador tras cada punto, indexado por el inicio del punto (los que no cuentan no tienen)
    out = {f'{r["start"]:.2f}': str(after) for r, (_, after, _) in zip(scoring, played)}
    status = {f'{r["start"]:.2f}': st for r, (_, _, st) in zip(scoring, played) if st != "ok"}
    return {"scores": out, "status": status, "initial": str(start),
            "final": str(played[-1][1] if played else start)}


@app.put("/m/{mid}/court")
async def put_court(mid: str, request: Request):
    """Recibe {nombre: [x_px, y_px]} en coordenadas del proxy y calcula la homografía imagen→metros."""
    try:
        from padel.perception.players import stale

        md = _md(mid)
        return {**courtlib.save(md, (await request.json())["points"]), "players_stale": stale(md)}
    except ValueError as e:
        raise HTTPException(400, str(e))


# ── bola ────────────────────────────────────────────────────────────
@app.get("/m/{mid}/ball", response_class=HTMLResponse)
def ball_page(mid: str):
    _md(mid)
    return (STATIC / "ball.html").read_text()


@app.get("/m/{mid}/ball/clips")
def ball_clips(mid: str):
    return _read_json(_md(mid) / "ball" / "clips.json", [])


@app.get("/m/{mid}/size")
def size(mid: str):
    """Tamaño de la imagen de análisis (en sus píxeles van las etiquetas de bola y la calibración)."""
    return proxy_size_of(_md(mid))


@app.get("/m/{mid}/ball/frame/{clip}/{k}")
def ball_frame(mid: str, clip: str, k: int):
    f = _md(mid) / "ball" / "frames" / clip / f"{k:02d}.jpg"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.get("/m/{mid}/ball/pred")
def ball_pred(mid: str):
    return _read_json(_md(mid) / "ball" / "pred.json", {})


@app.get("/m/{mid}/ball/labels")
def ball_get_labels(mid: str):
    return _read_json(_md(mid) / "ball" / "labels.json", {})


@app.put("/m/{mid}/ball/labels")
async def ball_put_labels(mid: str, request: Request):
    data = await request.json()
    _write_json(_md(mid) / "ball" / "labels.json", data)
    return {"ok": True, "frames": sum(len(v) for v in data.values())}
