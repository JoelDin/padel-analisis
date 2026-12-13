"""Proceso completo de un vídeo, paso a paso, con el progreso en data/<id>/status.json para la web.

Cada paso se salta si ya está hecho (salvo que se pida rehacerlo). Se lanza con `padel analizar`, que
además abre la web del partido, o desde la propia web (botones de recalcular).
"""

import json
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from padel.config import Match, MatchDir

STEPS = [("ingest", "Preparar vídeo (audio, proxy y golpes)"),
         ("pista", "Calibrar la pista"),
         ("jugadores", "Detectar jugadores"),
         ("puntos", "Detectar puntos"),
         ("identidad", "Reconocer a los jugadores"),
         ("bola", "Preparar clips para etiquetar la bola"),
         ("bola_puntos", "Seguir la bola en cada punto (para proponer quién ganó)"),
         ("video", "Montar el vídeo con solo los puntos")]
MEMORY_MAX = "7G"                 # el portátil tiene 13 GB: un proceso que se pase muere él solo, no el escritorio
_lock = threading.Lock()          # un proceso pesado a la vez (la GPU es una)
_running: dict[str, threading.Thread] = {}


def status(md: MatchDir) -> dict:
    p = md / "status.json"
    st = json.loads(p.read_text()) if p.exists() else {}
    st.setdefault("steps", {})
    done = {"ingest": md / "audio_hits.parquet", "pista": md / "court.json", "jugadores": md / "players.parquet",
            "puntos": md / "points.json", "identidad": md / "identity" / "crops.parquet",
            "bola": md / "ball" / "clips.json", "bola_puntos": md / "winner_feats.parquet", "video": output_video(md)}
    for k, label in STEPS:
        st["steps"].setdefault(k, {"label": label, "state": "hecho" if done[k].exists() else "pendiente", "msg": ""})
    from padel.perception.players import stale
    if st["steps"]["jugadores"]["state"] == "hecho" and stale(md):
        st["steps"]["jugadores"].update(state="pendiente", msg="la calibración ha cambiado: hay que volver a "
                                        "detectarlos (si no, se pierden los del fondo)")
    st["running"] = md.id in _running and _running[md.id].is_alive()
    if not st["running"]:            # la web se cerró a mitad de un paso: no sigue en curso
        for v in st["steps"].values():
            if v["state"] == "en curso":
                v.update(state="interrumpido", msg="se cerró la web a mitad; vuelve a lanzarlo")
    return st


def _set(md: MatchDir, step: str, state: str, msg: str = "") -> None:
    st = status(md)
    st["steps"][step].update(state=state, msg=msg, t=time.time())
    st.pop("running", None)
    tmp = (md / "status.json").with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, ensure_ascii=False))
    tmp.replace(md / "status.json")


def output_dir(md: MatchDir) -> Path:
    """Carpeta de resultados del partido, junto al vídeo original (con varios archivos, junto al primero):
    vídeo de puntos, su índice y, cuando se sepa quién gana cada punto, el marcador y las estadísticas."""
    from padel.video import parts

    v = parts(md.match.video)[0]
    return v.with_name(f"{v.stem} - resultados")


def output_video(md: MatchDir) -> Path:
    return output_dir(md) / "puntos.mp4"


def _ingest(md: MatchDir, redo: bool) -> None:
    from padel.ingest import ingest
    from padel.perception.audio_hits import detect_hits

    if not redo and (md / "audio_hits.parquet").exists() and (md / "proxy.mp4").exists():
        return
    ingest(md, md.match)
    detect_hits(md / "audio.wav").to_parquet(md / "audio_hits.parquet")


def _pista(md: MatchDir, redo: bool) -> str:
    from padel import court

    court.background(md)
    if not redo and (md / "court.json").exists():
        return "ya calibrada"
    return "automática: revísala en la pestaña Pista" if court.auto_calibrate(md) else \
        "no se pudo calibrar sola: márcala en la pestaña Pista"


def _cli(args: list[str], log) -> str:
    """Una orden de `padel` en un proceso aparte con la memoria limitada; devuelve su última línea."""
    cmd = [sys.executable, "-m", "padel.cli", *args]
    if shutil.which("systemd-run"):
        cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={MEMORY_MAX}",
               "-p", "MemorySwapMax=1G", *cmd]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    last = ""
    for line in proc.stdout:
        line = line.strip()
        if line and "WARN" not in line:
            last = line
            log(line)
    if proc.wait():
        raise RuntimeError(f"falló (código {proc.returncode}): {last}")
    return last


def _jugadores(md: MatchDir, redo: bool, log) -> str:
    from padel.perception.players import stale

    if not redo and (md / "players.parquet").exists() and not stale(md):
        return ""
    return _cli(["players", md.id], log)


def _puntos(md: MatchDir, redo: bool, log) -> str:
    from padel.review import doubts

    if redo or not (md / "points.json").exists():
        _cli(["points", md.id], log)
    n = len(json.loads((md / "points.json").read_text())["points"])
    return f"{n} puntos, {len(doubts(md))} dudosos"


def _identidad(md: MatchDir, redo: bool) -> str:
    from padel.perception import identity
    from padel.scoring.auto import score_match

    if not redo and (md / "identity" / "crops.parquet").exists():
        return "ya hecho"
    df = identity.collect(md, score_match(md)["points"])
    return f"{len(df)} fotos de jugadores: di quién es quién en la pestaña Partido"


def _bola_puntos(md: MatchDir, redo: bool, log) -> str:
    if redo:
        (md / "winner_feats.parquet").unlink(missing_ok=True)
    return _cli(["ball-points", md.id], log)


def _bola(md: MatchDir) -> str:
    from padel.perception.ball_data import make_clips

    if (md / "ball" / "clips.json").exists():
        return "ya preparados"
    return f"{len(make_clips(md, n=40))} clips listos en la pestaña Bola"


def _video(md: MatchDir, redo: bool, log) -> str:
    if not redo and output_video(md).exists():
        return f"ya está: {output_video(md).name}"
    output_dir(md).mkdir(exist_ok=True)
    return _cli(["cut", md.id, "--auto", "--out", str(output_video(md))], log)


def run(md: MatchDir, steps: list[str] | None = None, redo: bool = False) -> None:
    """Ejecuta los pasos indicados (por defecto todos) en orden; los que se nombran se rehacen."""
    steps = steps or [k for k, _ in STEPS]
    with _lock:
        for k in steps:
            log = lambda m, k=k: _set(md, k, "en curso", m.strip())
            _set(md, k, "en curso")
            try:
                msg = {"ingest": lambda: _ingest(md, redo),
                       "pista": lambda: _pista(md, redo),
                       "jugadores": lambda: _jugadores(md, redo, log),
                       "puntos": lambda: _puntos(md, redo, log),
                       "identidad": lambda: _identidad(md, redo),
                       "bola": lambda: _bola(md),
                       "bola_puntos": lambda: _bola_puntos(md, redo, log),
                       "video": lambda: _video(md, redo, log)}[k]()
                _set(md, k, "hecho", msg or "")
            except Exception as e:
                _set(md, k, "error", f"{type(e).__name__}: {e}")
                traceback.print_exc()
                return


def start(md: MatchDir, steps: list[str] | None = None, redo: bool = False) -> bool:
    """Lanza `run` en segundo plano; False si ya hay algo en marcha para este partido."""
    if md.id in _running and _running[md.id].is_alive():
        return False
    th = threading.Thread(target=run, args=(md, steps, redo), daemon=True)
    _running[md.id] = th
    th.start()
    return True


def new_match(videos: list[Path], video_id: str) -> MatchDir:
    """Partido nuevo con uno o varios archivos (en el orden en que se grabaron)."""
    from padel.video import write_concat

    md = MatchDir(video_id)
    if not (md / "match.json").exists():
        md.root.mkdir(parents=True, exist_ok=True)
        video = videos[0].resolve() if len(videos) == 1 else write_concat(videos, md / "videos.ffconcat")
        md.save_match(Match(video=str(video)))
    return md
