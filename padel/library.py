"""La biblioteca de partidos: fichas, explorador de vídeos, partido nuevo, papelera y copias de seguridad.

Todo lo que necesita la pantalla de inicio. Los vídeos originales nunca se mueven ni se borran: a la papelera
(data/.papelera) solo va la carpeta de trabajo del partido, y se puede recuperar.
"""

import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import zipfile
from functools import lru_cache
from pathlib import Path

from padel import pipeline, review
from padel.config import DATA_DIR, WEB, Match, MatchDir, write_atomic
from padel.video import VIDEO_EXT, _probe_one, missing, mounts, parts, there

DEFAULT_NAMES = {"A1", "A2", "B1", "B2"}
TRASH = DATA_DIR / ".papelera"
SETTINGS = DATA_DIR / ".ajustes.json"
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "padel_recortes"
BACKUP_DIR = Path.home() / "padel_copias"
BACKUP_FILES = ["match.json", "court.json", "labels.json", "review.json", "winners.json", "points.json",
                "videos.ffconcat", "identity/names.json", "ball/labels.json", "ball/clips.json"]


def _json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


# ── fichas ──────────────────────────────────────────────────────────
def match_date(md: MatchDir, m: Match) -> str | None:
    """Fecha de la grabación: la del nombre del vídeo (DJI_20260103…), la de la carpeta o la del archivo."""
    try:
        v = parts(m.video)[0]
    except FileNotFoundError:
        v = Path(md.id)
    for name in (v.name, md.id):
        g = re.search(r"(20\d\d)[-_]?(\d\d)[-_]?(\d\d)", name)
        if g:
            try:
                return datetime.date(int(g[1]), int(g[2]), int(g[3])).isoformat()
            except ValueError:
                pass
    try:
        return datetime.date.fromtimestamp(v.stat().st_mtime).isoformat()
    except OSError:
        return None


def title(md: MatchDir, m: Match) -> str:
    if m.title:
        return m.title
    d = match_date(md, m)
    return f"Partido del {int(d[8:])}/{int(d[5:7])}/{d[:4]}" if d else md.id


def progress(md: MatchDir) -> dict:
    """Cuánto falta de lo que hace el usuario (sin calcular el marcador: es para la lista de partidos)."""
    from padel.scoring import auto

    try:
        segs = review.apply(md)
        answered = sum(1 for a in auto.answers(md, segs) if (a or {}).get("winner") in ("A", "B"))
        doubts = sum(1 for d in review.doubts(md) if not d["answer"])
    except (ValueError, KeyError, OSError):
        segs, answered, doubts = [], 0, 0
    return {"points": len(segs), "answered": answered, "doubts": doubts}


def named(m: Match) -> bool:
    return not any(n in DEFAULT_NAMES for t in m.teams.values() for n in t)


def next_step(md: MatchDir, m: Match, st: dict, pr: dict, lost: list) -> dict:
    """Lo siguiente que hay que hacer: una sola cosa."""
    S = st["steps"]
    go = lambda tab, text: {"tab": tab, "text": text}
    if st["running"]:
        return go("analisis", "Analizando")
    if st["queued"]:
        return go("analisis", "Esperando su turno")
    todo = [k for k in pipeline.AUTO if S[k]["state"] != "hecho"]
    if lost and todo:
        return go("analisis", "Buscar los vídeos")
    bad = next((k for k in S if S[k]["state"] == "error"), None)
    if bad:
        return go("analisis", "Ver qué ha fallado")
    if S["ingest"]["state"] == "hecho" and S["pista"]["state"] == "pendiente" and S["pista"]["msg"]:
        return go("pista", "Marcar la pista")
    if todo == ["ingest"]:                 # todo analizado, pero falta la copia ligera para verlo
        return go("analisis", "Preparar el vídeo")
    if todo:
        return go("analisis", "Seguir el análisis" if S["ingest"]["state"] == "hecho" else "Empezar el análisis")
    if not named(m):
        return go("partido", "Poner los jugadores")
    if (_json(md / "court.json", {}).get("auto") or "").startswith("automática"):
        return go("pista", "Revisar la pista")
    if pr["doubts"]:
        return go("dudosos", "Revisar los puntos dudosos")
    if pr["answered"] < pr["points"]:
        return go("ganador", "Decir quién ganó" if not pr["answered"] else "Seguir diciendo quién ganó")
    if not output_ready(md):               # responder se puede sin los originales; montar el vídeo, no
        return go("analisis", "Buscar los vídeos") if lost else go("resultados", "Montar el vídeo")
    return go("resultados", "Rehacer el vídeo" if pipeline.output_stale(md) else "Ver los resultados")


def output_ready(md: MatchDir) -> bool:
    return there(pipeline.output_video(md))


def card(md: MatchDir) -> dict:
    m, meta, st = md.match, _json(md / "meta.json", {}), pipeline.status(md)
    lost, pr = [] if WEB else missing(m.video), progress(md)
    S = st["steps"]
    auto = [S[k] for k in pipeline.AUTO]
    current = next(({"key": k, "label": s["label"], "msg": s["msg"], "pct": s["pct"], "eta": s["eta"]}
                    for k, s in S.items() if s["state"] == "en curso"), None)
    done = sum(s["state"] == "hecho" for s in auto)
    state = "en marcha" if st["running"] else "en cola" if st["queued"] else \
        "error" if any(s["state"] == "error" for s in S.values()) else "listo" if output_ready(md) else "pendiente"
    d = pipeline.output_dir(md)
    return {"id": md.id, "title": title(md, m), "date": match_date(md, m), "teams": m.teams, "named": named(m),
            "result": m.known_result, "duration": meta.get("duration"), "thumb": (md / "background.jpg").exists(),
            "videos_ok": not lost, "missing": [str(p) for p in lost], "proxy": (md / "proxy.mp4").exists(),
            "state": state, "step": current, "done": done, "total": len(auto), **pr,
            "output": {"video": (d / "puntos.mp4").exists(), "stats": (d / "estadisticas.pdf").exists()},
            "next": next_step(md, m, st, pr, lost)}


def cards() -> list[dict]:
    out = []
    for md in MatchDir.all():
        try:
            out.append(card(md))
        except Exception as e:                # un partido con los datos rotos no puede tapar a los demás
            out.append({"id": md.id, "title": md.id, "date": None, "teams": {"A": [], "B": []}, "named": False,
                        "result": None, "duration": None, "thumb": False, "videos_ok": True, "missing": [], "proxy": False,
                        "state": "error", "step": None, "done": 0, "total": len(pipeline.AUTO), "points": 0, "answered": 0,
                        "doubts": 0, "output": {"video": False, "stats": False},
                        "next": {"tab": "analisis", "text": "Ver qué ha fallado"}, "problem": f"{type(e).__name__}: {e}"})
    return sorted(out, key=lambda c: (c["date"] or "", c["id"]), reverse=True)


def thumb(md: MatchDir) -> Path | None:
    """Foto pequeña de la pista para la ficha."""
    src, out = md / "background.jpg", md / "thumb.jpg"
    if not src.exists():
        return None
    if WEB:                          # sin Pillow cargado: la foto entera, que ya está en memoria
        return src
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        from PIL import Image

        im = Image.open(src).convert("RGB")
        im.thumbnail((720, 720))
        tmp = md / "thumb.tmp.jpg"
        im.save(tmp, quality=85)
        tmp.replace(out)
    return out


# ── explorador de vídeos ────────────────────────────────────────────
def _entries(d: Path) -> tuple[list[Path], list[Path]]:
    dirs, vids = [], []
    with os.scandir(d) as it:
        for e in it:
            if e.name.startswith(".") or e.name in ("$RECYCLE.BIN", "System Volume Information", "lost+found"):
                continue
            try:
                if e.is_dir():
                    dirs.append(Path(e.path))
                elif Path(e.name).suffix.lower() in VIDEO_EXT:
                    vids.append(Path(e.path))
            except OSError:
                continue
    return dirs, vids


def places() -> list[dict]:
    home = Path.home()
    out = [{"name": "Carpeta personal", "path": str(home), "icon": "home"}]
    seen = set()
    for n in ("Vídeos", "Videos", "Descargas", "Downloads"):
        if (home / n).is_dir() and (home / n).resolve() not in seen:       # a veces una es un enlace a la otra
            seen.add((home / n).resolve())
            out.append({"name": n, "path": str(home / n), "icon": "folder"})
    return out + [{"name": p.name, "path": str(p), "icon": "disk"} for p in mounts()]


def browse(path: str | None) -> dict:
    d = Path(path).expanduser() if path else Path(_json(SETTINGS, {}).get("folder") or Path.home())
    if not path and not d.is_dir():
        d = Path.home()
    d = d.resolve()
    if not d.is_dir():
        raise FileNotFoundError(f"no existe la carpeta {d}")
    dirs, vids = _entries(d)
    used = {}
    for md in MatchDir.all():
        try:
            for p in parts(md.match.video):
                used.setdefault(p.name, md.id)
        except (OSError, ValueError):
            continue
    rows = []
    for v in sorted(vids, key=lambda p: p.name.lower()):
        try:
            st = v.stat()
        except OSError:
            continue
        rows.append({"name": v.name, "path": str(v), "size": st.st_size, "mtime": st.st_mtime, "used_by": used.get(v.name)})
    sub = []
    for p in sorted(dirs, key=lambda p: p.name.lower()):
        try:
            n = len(_entries(p)[1])
        except OSError:
            continue
        sub.append({"name": p.name, "path": str(p), "videos": n})
    return {"path": str(d), "name": d.name or "/", "parent": str(d.parent) if d.parent != d else None,
            "places": places(), "dirs": sub, "videos": rows}


@lru_cache(maxsize=512)
def _info(path: str, mtime_ns: int, size: int) -> dict:
    return {**_probe_one(Path(path)), "size": size}


def video_info(path: str) -> dict:
    p = _video(path)
    st = p.stat()
    return _info(str(p), st.st_mtime_ns, st.st_size)


def _video(path: str) -> Path:
    p = Path(path)
    if p.suffix.lower() not in VIDEO_EXT or not p.is_file():
        raise FileNotFoundError(f"no encuentro el vídeo {p.name}")
    return p


_thumbs = threading.Semaphore(2)              # el disco externo no puede con muchos a la vez


def video_thumb(path: str) -> Path:
    p = _video(path)
    st = p.stat()
    out = CACHE / "miniaturas" / (hashlib.sha1(f"{p}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest() + ".jpg")
    if out.exists():
        return out
    dur = video_info(path)["duration"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.stem}.{threading.get_ident()}.tmp.jpg")
    with _thumbs:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{dur * 0.2:.1f}", "-i", str(p), "-map", "0:v:0",
                        "-frames:v", "1", "-vf", "scale=360:-2", "-q:v", "4", str(tmp)], capture_output=True, timeout=60)
    if not tmp.exists():
        raise FileNotFoundError(f"no se puede sacar una imagen de {p.name}")
    tmp.replace(out)
    return out


# ── partido nuevo ───────────────────────────────────────────────────
class Exists(Exception):
    def __init__(self, mid: str):
        super().__init__("ya hay un partido con esos vídeos")
        self.id = mid


def clean_teams(teams: dict) -> dict[str, list[str]]:
    out = {t: [str(n).strip() for n in teams.get(t, [])] for t in ("A", "B")}
    names = out["A"] + out["B"]
    if any(len(out[t]) != 2 for t in out) or not all(names):
        raise ValueError("cada pareja tiene que tener dos jugadores con nombre")
    if len({n.lower() for n in names}) < 4:
        raise ValueError("hay dos jugadores con el mismo nombre: añade una inicial para distinguirlos")
    if any(len(n) > 40 for n in names):
        raise ValueError("hay un nombre demasiado largo")
    return out


def create(videos: list[str], title: str | None = None, teams: dict | None = None, rules: dict | None = None) -> MatchDir:
    paths = sorted({_video(v).resolve() for v in videos}, key=lambda p: p.name)       # la cámara los numera en orden
    if not paths:
        raise ValueError("elige al menos un vídeo")
    names = {p.name for p in paths}
    for md in MatchDir.all():
        try:
            if {p.name for p in parts(md.match.video)} == names:
                raise Exists(md.id)
        except (OSError, ValueError):
            continue
    infos = [_probe_one(p) for p in paths]
    if not all(i["audio"] for i in infos):
        raise ValueError("el vídeo no tiene sonido, y sin oír los golpes no se pueden encontrar los puntos")
    key = lambda i: (i["width"], i["height"], i["codec"], round(i["fps"]))
    if len({key(i) for i in infos}) > 1:
        raise ValueError("los vídeos están grabados con distinta calidad: no se pueden juntar en un partido")
    given = clean_teams(teams) if teams and any(str(n).strip() for t in teams.values() for n in t) else None
    m = Match(video=str(paths[0]), title=(title or "").strip() or None)
    if given:
        m.teams = given
    if rules:
        m.rules = type(m.rules)(**{**m.rules.model_dump(), **rules})
    g = re.search(r"(20\d\d)[-_]?(\d\d)[-_]?(\d\d)", paths[0].name)
    base = "".join(g.groups()) if g else datetime.date.fromtimestamp(paths[0].stat().st_mtime).strftime("%Y%m%d")
    mid, n = f"{base}_partido", 2
    while (DATA_DIR / mid).exists():
        mid, n = f"{base}_partido_{n}", n + 1
    md = pipeline.new_match(paths, mid)
    m.video = md.match.video
    md.save_match(m)
    remember_folder(paths[0].parent)
    return md


def remember_folder(d: Path) -> None:
    write_atomic(SETTINGS, json.dumps({**_json(SETTINGS, {}), "folder": str(d)}, ensure_ascii=False))


# ── cambiar nombres sin perder las respuestas ───────────────────────
def renames(old: dict, new: dict) -> dict[str, str]:
    """{viejo: nuevo} de los nombres corregidos. Reordenar a los dos de una pareja (o cambiar un nombre por otro que
    ya jugaba) no es renombrar."""
    before, after = {n for t in old.values() for n in t}, {n for t in new.values() for n in t}
    return {a: b for t in ("A", "B") for a, b in zip(old.get(t, []), new.get(t, []))
            if a != b and b not in before and a not in after}


def rename_players(md: MatchDir, old: dict, new: dict) -> dict[str, str]:
    """Las respuestas guardan los nombres: si se corrige uno, se cambia también ahí. Devuelve {viejo: nuevo}."""
    ren = renames(old, new)
    if not ren:
        return {}
    p = md / "winners.json"
    if p.exists():
        W = json.loads(p.read_text())
        for r in W.values():
            if r.get("by") in ren:
                r["by"] = ren[r["by"]]
        write_atomic(p, json.dumps(W, indent=1, ensure_ascii=False))
    p = md / "identity" / "names.json"
    if p.exists():
        write_atomic(p, json.dumps({t: {ren.get(n, n): v for n, v in d.items()} for t, d in json.loads(p.read_text()).items()}))
    p = md / "labels.json"
    if p.exists():
        L = json.loads(p.read_text())
        for r in L.get("rallies", []):
            for k in ("by", "server"):
                if r.get(k) in ren:
                    r[k] = ren[r[k]]
        write_atomic(p, json.dumps(L, indent=1, ensure_ascii=False))
    return ren


# ── papelera ────────────────────────────────────────────────────────
def trash(md: MatchDir) -> None:
    TRASH.mkdir(parents=True, exist_ok=True)
    md.root.rename(TRASH / f"{md.id}@{time.strftime('%Y%m%d-%H%M%S')}")


def trashed() -> list[dict]:
    if not TRASH.exists():
        return []
    out = []
    for p in TRASH.iterdir():
        mid, _, when = p.name.rpartition("@")
        if not mid or not (p / "match.json").exists():
            continue
        md = MatchDir(mid)
        md.root = p
        try:
            t = title(md, md.match)
        except ValueError:
            t = mid
        out.append({"name": p.name, "id": mid, "title": t,
                    "when": datetime.datetime.strptime(when, "%Y%m%d-%H%M%S").isoformat()})
    return sorted(out, key=lambda x: x["when"], reverse=True)


def restore(name: str) -> str:
    src = TRASH / name
    if name not in {x["name"] for x in trashed()}:
        raise FileNotFoundError("ese partido ya no está en la papelera")
    mid = name.rpartition("@")[0]
    if (DATA_DIR / mid).exists():
        raise ValueError(f"ya hay un partido «{mid}» en la biblioteca")
    src.rename(DATA_DIR / mid)
    return mid


# ── copias de seguridad ─────────────────────────────────────────────
def backup(dest: Path | None = None) -> dict:
    """Todo lo hecho a mano (respuestas, etiquetas, calibraciones, datos de los partidos) en un .zip con la fecha."""
    dest = dest or BACKUP_DIR
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"padel_{datetime.datetime.now():%Y-%m-%d_%H%M%S}.zip"
    n, matches = 0, MatchDir.all()
    tmp = out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for md in matches:
            for f in BACKUP_FILES:
                p = md / f
                if p.exists():
                    z.write(p, p.relative_to(DATA_DIR))
                    n += 1
    tmp.replace(out)
    for old in sorted(dest.glob("padel_20*.zip"))[:-20]:              # se guardan las 20 últimas
        old.unlink()
    return {"file": str(out), "matches": len(matches), "files": n}


# ── el ordenador ────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def _gpu() -> str | None:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _size(d: Path) -> int:
    total = 0
    for cur, _, files in os.walk(d):
        for f in files:
            try:
                total += os.lstat(os.path.join(cur, f)).st_size
            except OSError:
                pass
    return total


def system() -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    u = shutil.disk_usage(DATA_DIR)
    pb = []
    for exe in ("ffmpeg", "ffprobe"):
        if not shutil.which(exe):
            pb.append({"level": "error", "text": f"Falta {exe}: instálalo con «sudo dnf install ffmpeg» (en Ubuntu o Debian, «sudo apt install ffmpeg»)."})
    if not _gpu():
        pb.append({"level": "aviso", "text": "No se ve una tarjeta NVIDIA: el análisis irá muy lento."})
    if u.free < 8e9:
        pb.append({"level": "aviso", "text": f"Quedan {u.free / 1e9:.1f} GB libres en el disco: un partido de hora y media ocupa unos 7."})
    zips = sorted(BACKUP_DIR.glob("padel_20*.zip"))
    last = datetime.datetime.fromtimestamp(zips[-1].stat().st_mtime).isoformat() if zips else None
    return {"disk": {"free": u.free, "total": u.total, "data": _size(DATA_DIR)}, "gpu": _gpu(), "problems": pb,
            "backup": {"last": last}}
