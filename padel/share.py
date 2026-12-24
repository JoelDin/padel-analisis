"""Llevarse un partido a otro sitio: un fichero .padel con los datos, las respuestas y, si se quiere, un vídeo ligero.

Sirve para revisarlo en la versión web (o en otro ordenador) y traer de vuelta las respuestas. Es un .zip con
dos cosas sin comprimir: `datos.zip` (lo de data/<id>/ que hace falta) y `video.mp4` (la copia ligera). Así la
web puede leer el vídeo directamente del fichero, sin cargarlo en memoria.

No lleva las rutas de este ordenador, solo los nombres de los vídeos.
"""

import io
import json
import re
import shutil
import zipfile
import zlib
from pathlib import Path

import pandas as pd

from padel.config import DATA_DIR, Match, MatchDir, write_atomic
from padel.video import is_concat, parts

FORMAT = 1
# lo único que se acepta al importar: nada de rutas raras ni ficheros que no toquen
FILES = ["match.json", "meta.json", "points.json", "review.json", "winners.json", "labels.json", "court.json",
         "background.jpg", "audio_hits.parquet", "players.parquet", "players_crops.json", "winner_feats.parquet",
         "identity/crops.parquet", "identity/names.json", "videos.ffconcat", "base.json"]
BASE = "base.json"      # cómo estaba el partido cuando se trajo de otro sitio
THUMB = re.compile(r"identity/thumbs/\d{1,6}\.jpg")
MAX_DATA = 400e6
LIGHT = "ligero.mp4"


def _concat(names: list[str]) -> str:
    return "ffconcat version 1.0\n" + "".join("file '" + n.replace("'", "'\\''") + "'\n" for n in names)


def _portable(md: MatchDir) -> dict[str, str]:
    """match.json, meta.json y la lista de vídeos sin las rutas de este ordenador."""
    m = md.match
    names = [Path(p).name for p in parts(m.video)] if not is_concat(m.video) or Path(m.video).exists() else []
    out = {}
    if is_concat(m.video):
        out["videos.ffconcat"] = _concat(names)
        m.video = "videos.ffconcat"
    else:
        m.video = names[0]
    out["match.json"] = m.model_dump_json(indent=1)
    if (md / "meta.json").exists():
        meta = json.loads((md / "meta.json").read_text())
        for p in meta.get("parts", []):
            p["file"] = Path(p["file"]).name
        out["meta.json"] = json.dumps(meta)
    return out


def export(md: MatchDir, video: bool = False) -> Path:
    """Escribe data/.exportar/<id>.padel y devuelve dónde está."""
    from padel.library import match_date, title

    buf, texts = io.BytesIO(), _portable(md)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        m = md.match
        z.writestr("partido.json", json.dumps({"app": "padel-recortes", "format": FORMAT, "id": md.id, "title": title(md, m),
                                               "date": match_date(md, m)}, ensure_ascii=False))
        for f in FILES:
            p = md / f
            if f in texts:
                z.writestr(f, texts[f])
            elif f == "players.parquet" and p.exists():
                import pyarrow.parquet as pq

                cols = [c for c in pq.read_schema(p).names if c != "kp"]       # la postura solo hace falta para la bola
                tmp = io.BytesIO()
                pd.read_parquet(p, columns=cols).to_parquet(tmp)
                z.writestr(f, tmp.getvalue())
            elif p.exists() and f != "videos.ffconcat":
                z.write(p, f)
        for p in sorted((md / "identity" / "thumbs").glob("*.jpg")):
            z.write(p, f"identity/thumbs/{p.name}")
    d = DATA_DIR / ".exportar"
    d.mkdir(exist_ok=True)
    for old in d.glob("*.padel"):             # solo se guarda la última exportación
        old.unlink(missing_ok=True)
    out, tmp = d / f"{md.id}.padel", d / f".{md.id}.tmp"
    light = md / LIGHT
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            z.writestr("datos.zip", buf.getvalue())
            if video and light.exists():
                z.write(light, "video.mp4")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def _open(src) -> tuple[zipfile.ZipFile, dict, zipfile.ZipFile | None]:
    bad = ValueError("ese fichero no es un partido exportado (.padel)")
    outer = None
    try:
        z = zipfile.ZipFile(src)
        if "datos.zip" in z.namelist():
            outer = z
            if z.getinfo("datos.zip").file_size > MAX_DATA:
                raise bad
            z = zipfile.ZipFile(io.BytesIO(z.read("datos.zip")))
        info = json.loads(z.read("partido.json"))
        if info.get("app") != "padel-recortes":
            raise bad
    except (zipfile.BadZipFile, zlib.error, KeyError, AttributeError, ValueError, RuntimeError, EOFError):
        with open(src, "rb") as f:
            cut = b"datos.zip" in f.read(64)          # empieza como un .padel, pero no está entero
        raise ValueError("ese fichero está incompleto o dañado: vuelve a descargarlo o a exportar el partido") if cut else bad
    if info.get("format", 0) > FORMAT:
        raise ValueError("ese partido se exportó con una versión más nueva de la aplicación: actualízala")
    if sum(i.file_size for i in z.infolist()) > MAX_DATA:
        raise ValueError("ese fichero es demasiado grande")
    return z, info, outer


def _docs(z: zipfile.ZipFile) -> dict:
    """Los .json de dentro, todos leídos y comprobados antes de escribir nada."""
    bad = ValueError("ese fichero está dañado: vuelve a exportar el partido")
    out = {f: {} for f in ("meta.json", "winners.json", "review.json", "labels.json", "identity/names.json", BASE)}
    try:
        out |= {f: json.loads(z.read(f)) for f in z.namelist() if f in FILES and f.endswith(".json")}
        if z.testzip():
            raise bad
    except (zipfile.BadZipFile, zlib.error, ValueError, RuntimeError, EOFError):
        raise bad
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    if "match.json" not in out or any(not isinstance(out[f], dict) for f in out if f != "players_crops.json"):
        raise bad
    for f in ("winners.json", "review.json"):
        if not all(re.fullmatch(r"\+?\d+(\.\d+)?", k) and isinstance(v, dict) for k, v in out[f].items()):
            raise ValueError("las respuestas de ese fichero están dañadas")
    L = out["labels.json"].get("rallies", [])
    if not isinstance(L, list) or not all(isinstance(r, dict) and num(r.get("start")) and num(r.get("end")) for r in L) \
            or not all(isinstance(v, dict) for v in out["identity/names.json"].values()):
        raise bad
    return out


def _same(md: MatchDir, m: Match, meta: dict) -> bool:
    """¿Es el mismo partido? Los mismos vídeos (por nombre) y la misma duración."""
    try:
        here = json.loads((md / "meta.json").read_text()) if (md / "meta.json").exists() else {}
        names = {p.name for p in parts(md.match.video)}
    except (OSError, ValueError):             # un partido de aquí con los datos rotos no impide traer los demás
        return False
    want = {p["file"] for p in meta.get("parts", [])} or {Path(m.video).name}
    return names == want and abs(here.get("duration", 0) - meta.get("duration", 0)) < 1


def import_(src) -> dict:
    """Trae un .padel. Si el partido ya está aquí, solo se añaden las respuestas y los datos del partido (antes se
    hace una copia de seguridad); si no, se crea. Devuelve {id, merged, answers}."""
    from padel import library

    z, info, outer = _open(src)
    names, docs = set(z.namelist()), _docs(z)
    m, meta = Match.model_validate(docs["match.json"]), docs["meta.json"]
    here = sorted(MatchDir.all(), key=lambda md: md.id != info.get("id"))       # si hay varios del mismo vídeo, el que se exportó
    old = next((md for md in here if _same(md, m, meta)), None) if meta else None
    if old:
        library.backup()
        return {"id": old.id, "merged": True, "answers": _merge(old, m, docs)}
    mid = re.sub(r"[^\w-]", "_", str(info.get("id") or "partido"))[:80].strip("_") or "partido"
    base, n = mid, 2
    while (DATA_DIR / mid).exists():
        mid, n = f"{base}_{n}", n + 1
    md = MatchDir(mid)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DATA_DIR / f".importando_{mid}"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        for f in names:
            if f in FILES or THUMB.fullmatch(f):
                (tmp / f).parent.mkdir(parents=True, exist_ok=True)
                (tmp / f).write_bytes(z.read(f))
        m.title = m.title or str(info.get("title") or "")[:80] or None
        if is_concat(m.video):
            if (tmp / "videos.ffconcat").exists():      # solo los nombres: nunca una ruta de fuera
                write_atomic(tmp / "videos.ffconcat", _concat([p.name for p in parts(tmp / "videos.ffconcat")]))
            m.video = str(md / "videos.ffconcat")
        else:
            m.video = Path(m.video).name
        write_atomic(tmp / "match.json", m.model_dump_json(indent=2))
        if meta:
            _save_base(tmp, m, docs)
        if outer and "video.mp4" in outer.namelist():
            with outer.open("video.mp4") as a, open(tmp / "proxy.mp4", "wb") as b:
                shutil.copyfileobj(a, b, 1 << 20)
        tmp.rename(md.root)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"id": mid, "merged": False, "answers": sum(1 for r in docs["winners.json"].values() if r.get("winner"))}


# ── juntar lo de fuera con lo de aquí ───────────────────────────────
def _save_base(d: Path, m: Match, docs: dict) -> None:
    """Lo que se ha traído, tal cual: al devolver el partido va con él y así se sabe qué se ha cambiado aquí."""
    keep = {f: docs[f] for f in ("winners.json", "review.json", "labels.json", "identity/names.json")}
    write_atomic(d / BASE, json.dumps({**keep, "match.json": m.model_dump(mode="json", exclude={"video"})}, ensure_ascii=False))


def _rename(d: dict, ren: dict[str, str]) -> dict:
    """Las respuestas con los nombres cambiados."""
    fix = lambda r: {k: ren.get(v, v) if k in ("by", "server") and isinstance(v, str) else v for k, v in r.items()}
    return {k: fix(v) for k, v in d.items()}


def _rename_looks(d: dict, ren: dict[str, str]) -> dict:
    """identity/names.json ({pareja: {nombre: colores}}) con los nombres cambiados."""
    return {t: {ren.get(n, n): v for n, v in x.items()} for t, x in d.items()}


def _join(mine: dict, theirs: dict, base: dict) -> dict:
    """Lo de fuera sobre lo de aquí, menos lo que fuera no se ha tocado desde que se exportó: ahí manda lo de aquí,
    que puede ser más nuevo. Lo que solo está aquí se conserva."""
    return {**mine, **{k: v for k, v in theirs.items() if k not in mine or k not in base or base[k] != v}}


def _known(base: dict, last: dict, mine: dict, theirs: dict) -> dict:
    """`base` es lo último que recibieron ellos y `last` lo último que nos llegó de ellos. Lo que sigue igual que
    entonces tampoco lo han tocado, aunque no esté en su base: si aquí se ha cambiado después, no hay que deshacerlo."""
    return {**base, **{k: v for k, v in last.items() if theirs.get(k) == v and (k not in mine or mine[k] != base.get(k))}}


def _join_labels(mine: list[dict], theirs: list[dict], base: list[dict], last: list[dict]) -> list[dict]:
    """Lo mismo con los puntos etiquetados a mano, que además se pueden mover o borrar y no se pueden repetir."""
    M, T, B, L = ({f"{r['start']:.2f}": r for r in x} for x in (mine, theirs, base, last))
    B = _known(B, L, M, T)
    out = {k: r for k, r in M.items() if k in T or B.get(k) != r}
    for k, r in T.items():
        if k in M:
            if k in B and B[k] != r:
                out[k] = r
        elif B.get(k) != r and not any(min(r["end"], x["end"]) - max(r["start"], x["start"]) > 0.5 for x in out.values()):
            out[k] = r
    return sorted(out.values(), key=lambda r: r["start"])


def _base(b: dict) -> tuple[dict, Match]:
    """Cómo estaba el partido cuando salió de aquí. Si no se sabe, vacío: lo que fuera sigue sin rellenar no cuenta."""
    try:
        was = Match.model_validate({**b.get("match.json", {}), "video": ""})
        rows = b.get("labels.json", {}).get("rallies", [])
        if all(isinstance(v, dict) for f in ("winners.json", "review.json", "identity/names.json") for v in b.get(f, {}).values()) \
                and all(isinstance(r["start"], (int, float)) for r in rows):
            return b, was
    except (ValueError, TypeError, AttributeError, KeyError):
        pass
    return {}, Match(video="")


def _merge(md: MatchDir, m: Match, docs: dict) -> int:
    """Junta lo de fuera con lo de aquí sin deshacer lo que aquí se haya cambiado mientras tanto. Devuelve cuántas
    respuestas cambian."""
    from padel import library

    try:
        got = json.loads((md / BASE).read_text())
    except (OSError, ValueError):             # nunca se ha traído nada, o no se puede leer: no se sabe qué era
        got = {}
    here, (base, was), (last, then) = md.match, _base(docs[BASE]), _base(got)
    dump = lambda x: x.model_dump(mode="json", exclude={"video", "title", "teams"})
    mine, theirs = dump(here), dump(m)
    before = _known(dump(was), dump(then) if last else {}, mine, theirs)
    new = {f: theirs[f] if theirs[f] != before[f] else mine[f] for f in mine}
    ok = set(m.teams) == {"A", "B"} and all(len(v) == 2 and all(v) for v in m.teams.values())
    names = lambda x: {"teams": x.teams, "title": x.title}
    old_names = _known(names(was), names(then) if last else {}, names(here), names(m))
    teams = m.teams if ok and m.teams != old_names["teams"] else here.teams
    read = lambda f: json.loads((md / f).read_text()) if (md / f).exists() else {}
    for f in ("review.json", "winners.json", "identity/names.json", "labels.json"):
        read(f)                               # si algo de aquí está dañado, que se sepa antes de tocar nada
    ren, ren0, ren1 = (library.renames(x.teams, teams) for x in (m, was, then))      # los nombres de fuera, como quedan
    ren_all = {**library.rename_players(md, here.teams, teams), **ren}
    for f in ("drive_by_set", "first_servers_by_set"):
        new[f] = [{t: ren_all.get(n, n) for t, n in d.items()} for d in new[f]]
    new["drive"] = {t: ren_all.get(n, n) for t, n in new["drive"].items()}
    changed = 0
    for f, named in (("review.json", _rename), ("winners.json", _rename), ("identity/names.json", _rename_looks)):
        old = read(f)
        new_, base_, last_ = named(docs[f], ren), named(base.get(f, {}), ren0), named(last.get(f, {}), ren1)
        out = _join(old, new_, _known(base_, last_, old, new_))
        if out != old:
            (md / f).parent.mkdir(exist_ok=True)
            write_atomic(md / f, json.dumps(out, indent=1, ensure_ascii=False))
            changed += sum(1 for k, v in out.items() if old.get(k) != v) if named is _rename else 0
    if "rallies" in docs["labels.json"]:
        old = read("labels.json")
        rows = lambda d, r: list(_rename(dict(enumerate(d.get("rallies", []))), r).values())
        out = _join_labels(old.get("rallies", []), rows(docs["labels.json"], ren), rows(base.get("labels.json", {}), ren0),
                           rows(last.get("labels.json", {}), ren1))
        if out != old.get("rallies", []):
            write_atomic(md / "labels.json", json.dumps({**old, "rallies": out}, indent=1, ensure_ascii=False))
    title = m.title if base and m.title and m.title != old_names["title"] else here.title or m.title
    md.save_match(Match.model_validate({**new, "teams": teams, "video": here.video, "title": title}))
    _save_base(md.root, m, docs)
    return changed


def make_light(md: MatchDir, log) -> str:
    """Copia muy ligera del vídeo (640 px, unos 200 MB por hora) para llevársela a la web o al móvil."""
    from padel.ingest import _check_whole, _ffmpeg, has_nvenc
    from padel.video import input_args

    meta = json.loads((md / "meta.json").read_text())
    local = (md / "proxy.mp4").exists()
    src = ["-i", str(md / "proxy.mp4")] if local else input_args(md.match.video)
    enc = ["-c:v", "h264_nvenc", "-preset", "p6", "-b:v", "420k", "-maxrate", "900k", "-bufsize", "1800k"] if has_nvenc() else \
        ["-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-maxrate", "900k", "-bufsize", "1800k"]
    audio = ["-i", str(md / "audio.wav"), "-map", "0:v:0", "-map", "1:a:0"] if local and (md / "audio.wav").exists() else \
        ["-map", "0:v:0", "-map", "0:a:0?"]
    tmp = md / "ligero.tmp.mp4"
    try:
        _ffmpeg(["-hwaccel", "cuda" if has_nvenc() else "auto", *src, *audio, "-vf", "scale=640:-2,fps=25", *enc, "-pix_fmt", "yuv420p", "-g", "50",
                 "-c:a", "aac", "-b:a", "40k", "-ac", "1", "-movflags", "+faststart", str(tmp)], meta["duration"], log)
        _check_whole(tmp, meta["duration"], str(md / "proxy.mp4") if local else md.match.video)
        tmp.replace(md / LIGHT)
    finally:
        tmp.unlink(missing_ok=True)
    return f"{(md / LIGHT).stat().st_size / 1e6:.0f} MB"
