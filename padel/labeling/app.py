"""Web local: biblioteca de partidos y, de cada uno, análisis, pista, datos, puntos dudosos, quién ganó y resultados.
`padel app` la abre en su propia ventana; `padel label` solo la sirve → http://localhost:PORT"""

import json
import os
import re
import signal
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote, urlsplit

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from padel import court as courtlib, library, pipeline, review
from padel.config import WEB, Match, MatchDir, Rules, write_atomic
from padel.court import COURT_POINTS
from padel.scoring.engine import PlayedPoint, initial, replay_played
from padel.stats import compute, to_dict
from padel.video import find_moved, missing, proxy_size_of, relink, there

STATIC = Path(__file__).parent / "static"
NO_STORE = {"Cache-Control": "no-store"}


@asynccontextmanager
async def _life(_):
    yield
    pipeline.stop_all()                 # que no quede un análisis huérfano comiéndose la GPU


app = FastAPI(lifespan=_life, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
LOCAL = {"localhost", "127.0.0.1", "[::1]", "testserver"}


@app.middleware("http")
async def only_local(request: Request, call_next):
    """La web lee carpetas y borra partidos: solo se atiende a sí misma, no a otras páginas abiertas en el navegador."""
    host = request.headers.get("host", "").lower()
    if (host.rsplit(":", 1)[0] if not host.endswith("]") else host) not in LOCAL:
        return JSONResponse({"detail": "solo se puede usar desde este ordenador"}, 403)
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD") and origin and urlsplit(origin).netloc.lower() != host:
        return JSONResponse({"detail": "petición de otra página"}, 403)
    if request.method == "GET" and request.headers.get("sec-fetch-site") == "cross-site" and request.url.path != "/":
        return JSONResponse({"detail": "petición de otra página"}, 403)
    r = await call_next(request)
    if request.url.path.startswith("/static/") or r.headers.get("content-type", "").startswith(("text/html", "application/json")):
        r.headers["Cache-Control"] = "no-cache"       # al actualizar la aplicación no se queda la versión vieja
    return r


@app.exception_handler(ValueError)
async def bad_value(_, e: ValueError):
    return JSONResponse({"detail": str(e) or "dato no válido"}, 422)


@app.exception_handler(FileNotFoundError)
async def not_found(_, e: FileNotFoundError):
    return JSONResponse({"detail": str(e)}, 404)


@app.exception_handler(Exception)
async def unexpected(_, e: Exception):
    return JSONResponse({"detail": f"{type(e).__name__}: {e}"}, 500)


def _md(mid: str) -> MatchDir:
    md = MatchDir(mid)
    if mid.startswith(".") or "/" in mid or not (md / "match.json").exists():
        raise HTTPException(404, f"el partido {mid} no existe")
    return md


def _read_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def _write_json(path: Path, data) -> None:
    write_atomic(path, json.dumps(data, indent=1, ensure_ascii=False))


_score_lock = threading.Lock()
_answers_lock = threading.Lock()        # leer, cambiar y guardar las respuestas o los datos del partido, de una en una


async def _change(work):
    """Hace `work` con el cerrojo cogido y fuera del bucle: esperarlo en el bucle dejaría colgada la aplicación
    entera (el que lo tiene necesita el bucle para acabar). Lo que se cambia se lee dentro de `work`."""
    def locked():
        with _answers_lock:
            return work()
    return await run_in_threadpool(locked)


def _key(k: str) -> str:
    if not re.fullmatch(r"\+?\d+(\.\d+)?", k):
        raise ValueError("ese punto no existe")
    return k


def _score(md: MatchDir) -> dict:
    """El marcador; si aún no se puede calcular, un 409 que dice qué falta."""
    from padel.scoring import auto

    for f, what in (("points.json", "detectar los puntos"), ("players.parquet", "detectar a los jugadores")):
        if not (md / f).exists():
            raise HTTPException(409, f"antes hay que {what}")
    with _score_lock:
        try:
            return auto.score_match(md)
        except (ValueError, FileNotFoundError) as e:
            raise HTTPException(409, str(e))


# ── páginas ─────────────────────────────────────────────────────────
def _page(name: str) -> str:
    """En la versión web todo cuelga de un prefijo (PADEL_ROOT) y la interfaz se entera por los atributos de <html>."""
    s, root = (STATIC / name).read_text(), os.environ.get("PADEL_ROOT", "")
    if root:
        s = s.replace("<html ", f'<html data-root="{root}" ', 1).replace('"/static/', f'"{root}/static/')
    return s.replace("<html ", '<html data-mode="web" ', 1) if WEB else s


@app.get("/", response_class=HTMLResponse)
def index():
    return _page("home.html")


@app.get("/m/{mid}", response_class=HTMLResponse)
def panel(mid: str):
    return _page("panel.html")          # si no existe, la propia página lo dice (con el 404 de /status)


@app.get("/m/{mid}/etiquetar", response_class=HTMLResponse)
def page(mid: str):
    _md(mid)
    return _page("label.html")


# ── biblioteca ──────────────────────────────────────────────────────
@app.get("/api/ping")
def ping():
    return {"app": "padel-recortes", "pid": os.getpid()}


@app.get("/api/matches")
def matches():
    return library.cards()


@app.get("/api/matches/{mid}")
def match_card(mid: str):
    return library.card(_md(mid))


@app.post("/api/matches")
def create_match(body: dict):
    rules = {k: body[k] for k in ("golden_point", "side_change", "final_set") if body.get(k) is not None}
    try:
        md = library.create(body.get("videos") or [], body.get("title"), body.get("teams"), rules)
    except library.Exists as e:
        return JSONResponse({"detail": str(e), "id": e.id}, 409)
    if body.get("start", True):
        pipeline.start(md)
    return {"id": md.id}


@app.get("/api/browse")
def browse(path: str | None = None):
    try:
        return library.browse(path)
    except PermissionError:
        raise HTTPException(403, "no hay permiso para abrir esa carpeta")


@app.get("/api/video_info")
def video_info(path: str):
    return library.video_info(path)


@app.get("/api/video_thumb")
def video_thumb(path: str):
    return FileResponse(library.video_thumb(path), media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.get("/api/system")
def system():
    return library.system()


@app.post("/api/backup")
def backup():
    return library.backup()


@app.get("/api/trash")
def trash_list():
    return library.trashed()


@app.post("/api/trash/restore")
def trash_restore(body: dict):
    return {"id": library.restore(str(body.get("name", "")))}


@app.post("/api/quit")
def quit_app(body: dict | None = None):
    if pipeline.busy_with() and not (body or {}).get("force"):
        raise HTTPException(409, "hay un análisis en marcha: si cierras, se para")
    pipeline.stop_all()
    threading.Timer(0.5, os.kill, args=(os.getpid(), signal.SIGINT)).start()
    return {"ok": True}


@app.get("/m/{mid}/thumb.jpg")
def match_thumb(mid: str):
    p = library.thumb(_md(mid))
    if not p:
        raise HTTPException(404, "aún no hay foto")
    return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


@app.post("/m/{mid}/title")
def set_title(mid: str, body: dict):
    md = _md(mid)
    with _answers_lock:
        m = md.match
        m.title = str(body.get("title") or "").strip()[:80] or None
        md.save_match(m)
    return {"title": library.title(md, m)}


@app.post("/m/{mid}/trash")
def trash_match(mid: str):
    md = _md(mid)
    if pipeline._job_of(mid)[0]:
        raise HTTPException(409, "este partido se está analizando: cancélalo antes")
    with _answers_lock:                 # que lo que se esté guardando no vuelva a crear la carpeta
        library.trash(md)
    return {"ok": True}


# ── análisis ────────────────────────────────────────────────────────
@app.get("/m/{mid}/status")
def get_status(mid: str):
    md = _md(mid)
    m, st, pr = md.match, pipeline.status(md), library.progress(md)
    lost = [] if WEB else missing(m.video)
    L = _read_json(md / "ball" / "labels.json", {})
    clips = _read_json(md / "ball" / "clips.json", [])
    busy = pipeline.busy_with()
    return {**st, **pr, "title": library.title(md, m), "busy_with": busy if busy != mid else None,
            "video_out": str(pipeline.output_video(md)), "videos_ok": not lost, "missing": [str(p) for p in lost],
            "has": {k: (md / f).exists() for k, f in
                    [("court", "court.json"), ("players", "players.parquet"), ("points", "points.json"),
                     ("background", "background.jpg"), ("proxy", "proxy.mp4")]},
            "ball": {"clips": len(clips), "frames": sum(len(v) for v in L.values()),
                     "done_clips": sum(1 for c in clips if len(L.get(c["id"], {})) >= c["n"])},
            "next": library.next_step(md, m, st, pr, lost), "disk_free": library.shutil.disk_usage(md.root).free}


@app.post("/m/{mid}/run")
def run_steps(mid: str, body: dict | None = None):
    body = body or {}
    if not pipeline.start(_md(mid), body.get("steps"), bool(body.get("redo"))):
        raise HTTPException(409, "este partido ya se está analizando")
    return {"ok": True}


@app.post("/m/{mid}/cancel")
def cancel(mid: str):
    _md(mid)
    if not pipeline.cancel(mid):
        raise HTTPException(409, "no hay nada en marcha")
    return {"ok": True}


def _find(md: MatchDir, folder: str | None = None) -> dict:
    v = md.match.video
    if v.endswith(".ffconcat") and not Path(v).exists():
        raise HTTPException(409, "se ha perdido la lista de vídeos del partido: vuelve a crearlo con «Nuevo partido»")
    from padel.video import parts

    lost = missing(v)
    found = find_moved(v, _read_json(md / "meta.json", {}), Path(folder) if folder else None) if lost else {}
    return {"videos": [{"path": str(p), "ok": p not in lost} for p in parts(v)],
            "found": [{"old": k, "new": n} for k, n in found.items()], "complete": all(found.values())}


@app.get("/m/{mid}/relocate")
def relocate_search(mid: str):
    return _find(_md(mid))


@app.post("/m/{mid}/relocate")
def relocate(mid: str, body: dict | None = None):
    md = _md(mid)
    if pipeline._job_of(mid)[0]:
        raise HTTPException(409, "espera a que acabe el análisis")
    r = _find(md, (body or {}).get("folder"))
    with _answers_lock:
        relink(md, {f["old"]: f["new"] for f in r["found"]})
    lost = [str(p) for p in missing(md.match.video)]
    return {"ok": not lost, "missing": lost}


# ── llevárselo y traerlo ────────────────────────────────────────────
@app.get("/m/{mid}/export")
def export_match(mid: str, video: int = 0):
    from padel import share

    md = _md(mid)
    name = re.sub(r'[/\\:*?"<>|]', "-", library.title(md, md.match))
    return FileResponse(share.export(md, bool(video)), media_type="application/octet-stream", filename=f"{name}.padel")


@app.post("/api/import")
async def import_match(request: Request):
    """Un .padel como cuerpo de la petición (se va escribiendo al disco: puede llevar vídeo)."""
    from padel import share

    library.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = library.DATA_DIR / f".importar_{time.time_ns()}.tmp"
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        return await _change(lambda: share.import_(tmp))
    finally:
        tmp.unlink(missing_ok=True)


# ── resultados ──────────────────────────────────────────────────────
KINDS = {".mp4": "video", ".pdf": "pdf", ".txt": "txt"}


def _results(md: MatchDir) -> list[dict]:
    d = pipeline.output_dir(md)
    out = []
    try:
        files = [(p, p.stat()) for p in sorted(d.iterdir()) if p.is_file() and not p.name.startswith(".") and ".tmp" not in p.name]
    except OSError:                          # aún no hay resultados, o se ha desconectado el disco
        return []
    for p, st in files:
        out.append({"name": p.name, "kind": KINDS.get(p.suffix.lower(), "otro"), "size": st.st_size, "mtime": st.st_mtime,
                    "url": f"/m/{quote(md.id)}/result/{quote(p.name)}"})
    return out


@app.get("/m/{mid}/results")
def results(mid: str):
    md = _md(mid)
    pr = library.progress(md)
    return {"dir": str(pipeline.output_dir(md)), "files": _results(md), "ready": there(pipeline.output_video(md)),
            "missing_winners": pr["points"] - pr["answered"], "stale": pipeline.output_stale(md)}


@app.get("/m/{mid}/result/{name}")
def result_file(mid: str, name: str, download: int = 0):
    md = _md(mid)
    if name not in {f["name"] for f in _results(md)}:
        raise HTTPException(404, "ese archivo ya no está")
    p = pipeline.output_dir(md) / name
    types = {".mp4": "video/mp4", ".pdf": "application/pdf", ".txt": "text/plain; charset=utf-8"}
    kw = {"filename": f"{library.title(md, md.match).replace('/', '-')} - {name}"} if download else {}
    return FileResponse(p, media_type=types.get(p.suffix.lower(), "application/octet-stream"), headers={"Cache-Control": "no-cache"}, **kw)


@app.post("/m/{mid}/open_folder")
def open_folder(mid: str):
    d = pipeline.output_dir(_md(mid))
    if not d.is_dir():
        raise HTTPException(404, "la carpeta de resultados se crea al montar el vídeo")
    try:
        subprocess.Popen(["xdg-open", str(d)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        raise HTTPException(500, f"no se puede abrir; está en {d}")
    return {"ok": True}


@app.get("/m/{mid}/informe.pdf")
def report(mid: str):
    """El informe en PDF con lo respondido hasta ahora, sin montar el vídeo."""
    import tempfile

    from fastapi.responses import Response

    from padel.report_pdf import build_pdf

    md = _md(mid)
    res, full, pts = _answered(md)
    if not pts:
        raise HTTPException(409, "aún no has dicho quién ganó ningún punto")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "informe.pdf"
        build_pdf(compute(pts, full), full, out, library.title(md, md.match), "Partido" if not res["missing"] else "Partido a medias")
        data = out.read_bytes()
    return Response(data, media_type="application/pdf", headers={"Content-Disposition": 'inline; filename="informe.pdf"'})


def _answered(md: MatchDir):
    """(marcador, partido con lo reconocido, puntos que ya tienen respuesta)."""
    from padel.scoring import auto

    res, m = _score(md), md.match
    known = {r["start"] for r in res["points"] if (r["answer"] or {}).get("winner") in ("A", "B")}
    return res, auto.filled_match(res, m), [p for p in auto.stats_points(res, m) if p.start in known]


@app.get("/m/{mid}/stats")
def get_stats(mid: str):
    """Las estadísticas con lo respondido hasta ahora (los puntos sin responder no cuentan)."""
    md = _md(mid)
    res, full, pts = _answered(md)
    n = len(res["points"])
    return {"ready": not res["missing"], "answered": n - res["missing"], "total": n, "teams": full.teams,
            "final": res["final"], "data": to_dict(compute(pts, full), full, pts) if pts else None}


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


def _set_times(rows) -> list[tuple]:
    out = [(a, b) for a, b in rows]
    last = None
    for i, t in enumerate(x for r in out for x in r):
        if t is None:
            continue
        if t < 0 or (last is not None and t <= last):
            raise ValueError(f"los tiempos del set {i // 2 + 1} no van en orden: cada marca tiene que ir después de la anterior")
        last = t
    return out


def _follow_start(m, before: float | None) -> None:
    """El partido empieza donde el set 1; si se borra esa marca, vuelve a contar desde el principio."""
    now = m.set_times[0][0] if m.set_times else None
    if now is not None:
        m.start_time = now
    elif before is not None and m.start_time == before:
        m.start_time = 0.0


@app.put("/m/{mid}/match")
async def put_match(mid: str, request: Request):
    md, body = _md(mid), await request.json()
    teams = library.clean_teams(body["teams"])

    def work():
        m = md.match
        ren, names = library.renames(m.teams, teams), {n for t in teams.values() for n in t}
        keep = lambda rows: [{t: ren.get(n, n) for t, n in d.items() if ren.get(n, n) in names} for d in rows]
        drive = keep(body.get("drive_by_set", m.drive_by_set))
        new = Match.model_validate({                    # todo comprobado antes de tocar ningún fichero
            **m.model_dump(), "teams": teams, "rules": {**m.rules.model_dump(), **body["rules"]},
            "known_result": body.get("known_result") or None, "first_server_team": body.get("first_server_team") or None,
            "drive_by_set": drive, "drive": drive[0] if drive else {},
            "first_servers_by_set": keep(body.get("first_servers_by_set", m.first_servers_by_set)),
            "set_times": _set_times(body.get("set_times", m.set_times))})
        _follow_start(new, m.set_times[0][0] if m.set_times else None)
        library.rename_players(md, m.teams, teams)
        md.save_match(new)
        return json.loads((md / "match.json").read_text())
    return await _change(work)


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
    md, b = _md(mid), await request.json()
    i, k = int(b["set"]) - 1, 0 if b["edge"] == "start" else 1
    if not 0 <= i < 5:
        raise ValueError("ese set no existe")

    def work():
        m = md.match
        began = m.set_times[0][0] if m.set_times else None
        times = [list(x) for x in m.set_times] + [[None, None] for _ in range(max(0, i + 1 - len(m.set_times)))]
        times[i][k] = b["t"]
        while times and times[-1] == [None, None]:
            times.pop()
        m.set_times = _set_times(times)
        _follow_start(m, began)
        md.save_match(m)
        return {"set_times": m.set_times}
    return await _change(work)


@app.get("/m/{mid}/doubts")
def get_doubts(mid: str):
    return review.doubts(_md(mid))


@app.post("/m/{mid}/review/add")
async def add_point(mid: str, request: Request):
    """Aquí empieza un punto: parte el punto detectado que lo contiene o añade uno que no se detectó."""
    md, t = _md(mid), round(float((await request.json())["t"]), 2)
    return {"key": await _change(lambda: review.start_here(md, t))}


@app.put("/m/{mid}/review/{key}")
async def put_review(mid: str, key: str, request: Request):
    md, k, ans = _md(mid), _key(key), await request.json()
    await _change(lambda: review.put(md, k, ans))
    return {"ok": True}


# ── quién ganó cada punto ───────────────────────────────────────────
@app.get("/m/{mid}/winners")
def get_winners(mid: str):
    """Los puntos con el marcador que mejor encaja con tus respuestas (y lo que falta por responder)."""
    from padel.scoring import auto

    md = _md(mid)
    res = auto.public(_score(md))
    return {**res, "teams": md.match.teams, "fps": _read_json(md / "meta.json", {}).get("fps", 30)}


@app.get("/m/{mid}/identity")
def get_identity(mid: str):
    """Fotos de los dos jugadores de cada pareja (separados por los turnos de saque) y lo reconocido por set."""
    from padel.scoring import auto

    md = _md(mid)
    res = auto.public(_score(md))
    from padel.perception.identity import load_names

    return {"identity": res["identity"], "teams": md.match.teams, "names": {t: list(v) for t, v in load_names(md).items()}}


@app.put("/m/{mid}/identity")
async def put_identity(mid: str, request: Request):
    """{"A": [nombre del grupo 0, nombre del grupo 1], "B": [...]}"""
    from padel.perception import identity

    md, chosen = _md(mid), await request.json()

    def work():
        ana = _score(md)["identity"]
        if not ana or not ana["sets"]:
            raise HTTPException(409, "aún no hay fotos de los jugadores")
        identity.save_names(md, ana, chosen)
    await _change(work)
    return await run_in_threadpool(get_identity, mid)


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

    md, k, body = _md(mid), _key(key), await request.json()
    await _change(lambda: auto.put(md, k, body))
    return {"ok": True}


@app.get("/m/{mid}/video")
def video(mid: str):
    p = _md(mid) / "proxy.mp4"
    if not p.exists():
        raise HTTPException(404, "falta la copia ligera del vídeo: se crea en el paso «Preparar el vídeo»")
    return FileResponse(p, media_type="video/mp4")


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
    await _change(lambda: _write_json(md / "labels.json", data))
    return await run_in_threadpool(score, mid)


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
    """Recibe {nombre: [x_px, y_px]} en coordenadas del proxy y calcula la homografía imagen→metros.
    Si el análisis estaba esperando la calibración, sigue solo."""
    md, body = _md(mid), await request.json()
    if WEB:
        raise HTTPException(409, "la pista se calibra con el programa del ordenador")
    if pipeline._job_of(mid)[0]:
        raise HTTPException(409, "espera a que acabe el análisis para cambiar la calibración")
    try:
        court = await run_in_threadpool(courtlib.save, md, body["points"])
    except ValueError as e:
        raise HTTPException(400, str(e))
    pipeline._save_step(md, "pista", "hecho", "revisada a mano")
    resumed = not (md / "players.parquet").exists() and not missing(md.match.video) and pipeline.start(md)
    return {**court, "players_stale": pipeline.stale(md), "resumed": resumed}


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
