"""Proceso completo de un vídeo, paso a paso, con el progreso en data/<id>/status.json para la web.

Hay una sola cola para todos los partidos (la GPU es una): lo que se pide mientras hay algo en marcha espera
su turno. Cada paso es un proceso aparte (`padel paso <id> <paso>`) con la memoria limitada, así que se puede
cancelar, si se pasa de memoria muere él solo y la web nunca se bloquea. Si se cierra la web, el proceso se
para (vigila a su padre). Lo ya hecho se salta, salvo que se pida rehacerlo.
"""

import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from padel.config import DATA_DIR, WEB, Match, MatchDir, write_atomic
from padel.video import missing, parts, there

STEPS = [("ingest", "Preparar el vídeo"),
         ("pista", "Calibrar la pista"),
         ("jugadores", "Detectar jugadores"),
         ("puntos", "Detectar puntos"),
         ("identidad", "Reconocer a los jugadores"),
         ("bola", "Preparar clips para etiquetar la bola"),
         ("bola_puntos", "Seguir la bola en cada punto (para proponer quién ganó)"),
         ("video", "Montar el vídeo con solo los puntos"),
         ("ligero", "Crear el vídeo ligero para la web")]
HELP = {"ingest": "Saca el sonido, busca los golpes y crea una copia ligera del vídeo.",
        "pista": "Busca las líneas de la pista para saber dónde está cada jugador en metros.",
        "jugadores": "Localiza a los cuatro jugadores en todo el vídeo. Es el paso más largo.",
        "puntos": "Decide cuándo se está jugando, con los golpes y la posición de los jugadores.",
        "identidad": "Saca fotos de cada jugador para saber quién es quién por la ropa.",
        "bola": "Fotogramas sueltos para enseñarle a la herramienta dónde está la bola.",
        "bola_puntos": "Sigue la bola para proponer quién ganó. Tarda horas y acierta poco más de la mitad.",
        "video": "Junta los puntos en un vídeo; si has dicho quién ganó cada uno, con marcador y estadísticas.",
        "ligero": "Una copia pequeña del partido para revisarlo en la web o en el móvil."}
AUTO = ["ingest", "pista", "jugadores", "puntos", "identidad"]     # lo que se hace solo al empezar un partido
# Memoria: el análisis nunca puede colgar el ordenador. Cada paso tiene un tope según lo que haya libre al empezar
# (si se pasa, muere él solo y no el escritorio) y no arranca si queda demasiado poco.
MEMORY_MAX_MB = 7000
MEMORY_KEEP_MB = 1500             # lo que siempre se deja libre para lo demás
MEMORY_MIN_MB = 2500              # con menos que esto para él, un paso no arranca
SWAP_MAX_MB = 512
VIDEO_BYTES_S = 3.5e6             # tamaño aproximado del vídeo final por segundo, para saber si cabe


class NeedsUser(Exception):
    """El análisis no puede seguir hasta que el usuario haga algo (no es un error)."""


# ── estado ──────────────────────────────────────────────────────────
_file_lock = threading.RLock()


def _done(md: MatchDir, k: str) -> bool:
    if k == "ingest" and WEB:
        return True
    if k == "ingest":
        return (md / "audio_hits.parquet").exists() and (md / "proxy.mp4").exists()
    if k == "video":
        return there(output_video(md))
    f = {"pista": "court.json", "jugadores": "players.parquet", "puntos": "points.json",
         "identidad": "identity/crops.parquet", "bola": "ball/clips.json", "bola_puntos": "winner_feats.parquet",
         "ligero": "ligero.mp4"}[k]
    return (md / f).exists()


def _load(md: MatchDir) -> dict:
    try:
        return json.loads((md / "status.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def stale(md: MatchDir) -> bool:
    """¿Se detectó a los jugadores con una calibración que ya no vale?"""
    if WEB:
        return False
    from padel.perception.players import stale as check

    return check(md)


def status(md: MatchDir) -> dict:
    while True:                       # el fichero y la cola, del mismo momento (el trabajo puede empezar o acabar entre medias)
        job, waiting = _job_of(md.id)
        saved = _load(md).get("steps", {})
        if _job_of(md.id) == (job, waiting):
            break
    running = job is not None and not waiting
    steps = {}
    for k, label in STEPS:
        s = {"state": "pendiente", "msg": "", "t": None, **saved.get(k, {}), "label": label, "help": HELP[k],
             "optional": k not in AUTO, "pct": None, "eta": None}
        # manda lo que hay en el disco: un paso «hecho» cuyo resultado ya no está, no está hecho
        if s["state"] in ("hecho", "pendiente", "en curso", "en cola"):
            was = s["state"]
            s["state"] = "hecho" if _done(md, k) else "pendiente"
            if was == "hecho" and s["state"] == "pendiente":
                s["msg"] = ""
            if was in ("en curso", "en cola") and not (job and k in job.steps):
                s.update(state="interrumpido", msg="se cerró la aplicación a mitad; vuelve a lanzarlo")
        if job and k in job.steps and k not in job.finished:
            s.update(state="en cola", msg="")
            if running and k == job.step:
                s.update(state="en curso", msg=job.msg, pct=job.pct, eta=job.eta())
        steps[k] = s
    if steps["ingest"]["state"] == "pendiente" and (md / "audio_hits.parquet").exists() and not (md / "proxy.mp4").exists():
        steps["ingest"]["msg"] = "falta la copia ligera del vídeo: sin ella no se puede ver en la aplicación"
    if steps["jugadores"]["state"] == "hecho" and stale(md):
        steps["jugadores"].update(state="pendiente", msg="la calibración ha cambiado: hay que volver a "
                                  "detectarlos (si no, se pierden los del fondo)")
    return {"steps": steps, "running": running, "queued": waiting}


def _save_step(md: MatchDir, step: str, state: str, msg: str = "") -> None:
    if not (md / "match.json").exists():       # se ha apartado a la papelera
        return
    with _file_lock:
        st = _load(md)
        st.setdefault("steps", {})[step] = {"label": dict(STEPS)[step], "state": state, "msg": msg, "t": time.time()}
        write_atomic(md / "status.json", json.dumps(st, indent=1, ensure_ascii=False))


# ── resultados ──────────────────────────────────────────────────────
def output_dir(md: MatchDir, need: float = 0) -> Path:
    """Carpeta de resultados del partido: junto al vídeo original (con varios archivos, junto al primero) o, si
    ahí no se puede escribir o no caben `need` bytes, en data/<id>/resultados. Donde se montó la última vez manda."""
    local = md / "resultados"
    v = parts(md.match.video)[0] if not _concat_lost(md) else None
    beside = v.with_name(f"{v.stem} - resultados") if v else local
    last = _output_info(md).get("dir")
    if v and last != str(beside) and there(beside / "puntos.mp4") and any(
            _output_info(o).get("dir") == str(beside) for o in MatchDir.all() if o.id != md.id):
        beside = v.with_name(f"{v.stem} - resultados ({md.id})")       # esa es de otro partido que empieza por el mismo archivo
    options = [beside, local]
    if last:
        options.insert(0, Path(last))
    for d in options:
        if there(d / "puntos.mp4") and (not need or _fits(d, need)):
            return d
    return beside if v and _fits(beside, need) else local


def _concat_lost(md: MatchDir) -> bool:
    v = Path(md.match.video)
    return v.suffix == ".ffconcat" and not v.exists()


def _fits(d: Path, need: float) -> bool:
    try:
        base = d if d.exists() else d.parent
        return base.is_dir() and os.access(base, os.W_OK) and shutil.disk_usage(base).free > need + 1e9 * bool(need)
    except OSError:
        return False


def output_video(md: MatchDir) -> Path:
    return output_dir(md) / "puntos.mp4"


def _output_info(md: MatchDir) -> dict:
    try:
        return json.loads((md / "salida.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def signature(md: MatchDir) -> str:
    """Huella de todo lo que decide el vídeo final: si cambia después de montarlo, el vídeo está anticuado."""
    h = hashlib.sha1()
    for f in ("points.json", "review.json", "winners.json", "labels.json"):
        p = md / f
        h.update(p.read_bytes() if p.exists() else b"-")
    h.update(json.dumps(md.match.model_dump(exclude={"title", "video"}), sort_keys=True).encode())
    return h.hexdigest()


def output_stale(md: MatchDir) -> bool:
    sig = _output_info(md).get("signature")
    return bool(sig) and there(output_video(md)) and sig != signature(md)


# ── pasos (cada uno corre en su propio proceso) ─────────────────────
def _ingest(md: MatchDir, redo: bool, log) -> str:
    from padel.ingest import ingest
    from padel.perception.audio_hits import detect_hits

    if redo or not (md / "audio.wav").exists() or not (md / "proxy.mp4").exists():
        ingest(md, md.match, force=redo, progress=log)
    wav, hits = md / "audio.wav", md / "audio_hits.parquet"
    if redo or not hits.exists() or hits.stat().st_mtime < wav.stat().st_mtime:      # sonido vuelto a sacar: los de antes no valen
        log("buscando los golpes en el sonido")
        tmp = md / "audio_hits.tmp.parquet"
        detect_hits(wav).to_parquet(tmp)
        tmp.replace(hits)
    return ""


def _pista(md: MatchDir, redo: bool, log) -> str:
    from padel import court

    court.background(md)
    if not redo and (md / "court.json").exists():
        return "ya calibrada"
    if court.auto_calibrate(md):
        return "automática: revísala en la pestaña Pista"
    raise NeedsUser("no se ha podido calibrar sola: márcala en la pestaña Pista y el análisis sigue")


def _jugadores(md: MatchDir, redo: bool, log) -> str:
    from padel.perception.players import detect_players

    if not redo and (md / "players.parquet").exists() and not stale(md):
        return ""
    meta = json.loads((md / "meta.json").read_text())
    df = detect_players(md.match.video, meta, md / "court.json", md / "players.parquet", progress=log)
    return f"{len(df)} detecciones"


def _puntos(md: MatchDir, redo: bool, log) -> str:
    from padel.events.model import find
    from padel.review import doubts

    if redo or not (md / "points.json").exists():
        write_atomic(md / "points.json", json.dumps(find(md.id), indent=1, default=float))
    n = len(json.loads((md / "points.json").read_text())["points"])
    return f"{n} puntos, {len(doubts(md))} dudosos"


def _identidad(md: MatchDir, redo: bool, log) -> str:
    from padel.perception import identity
    from padel.scoring.auto import score_match

    if not redo and (md / "identity" / "crops.parquet").exists():
        return "ya hecho"
    df = identity.collect(md, score_match(md)["points"])
    return f"{len(df)} fotos de jugadores: di quién es quién en la pestaña Partido"


def _bola_puntos(md: MatchDir, redo: bool, log) -> str:
    from padel.events import winner
    from padel.scoring.auto import score_match

    if redo:
        (md / "winner_feats.parquet").unlink(missing_ok=True)
    n = winner.track_points(md, score_match(md)["points"], log=log)
    res = score_match(md)               # calcula las pistas de los puntos nuevos
    return f"bola seguida en {n} puntos nuevos; {len(res['points'])} puntos"


def _bola(md: MatchDir, redo: bool, log) -> str:
    from padel.perception.ball_data import make_clips

    if (md / "ball" / "clips.json").exists():      # aunque se pida rehacer: los clips ya etiquetados no se pisan
        return "ya preparados"
    return f"{len(make_clips(md, n=40))} clips listos en Avanzado → Enseñar dónde está la bola"


def _video(md: MatchDir, redo: bool, log) -> str:
    from padel import cli, review

    if not redo and there(output_video(md)):
        return f"ya está: {output_video(md).name}"
    segs = review.apply(md)
    if not segs:
        raise RuntimeError("no hay ningún punto que montar")
    sig = signature(md)
    d = output_dir(md, need=sum(b - a + 1 for a, b in segs) * VIDEO_BYTES_S)
    d.mkdir(parents=True, exist_ok=True)
    msg = cli.make_video(md, d / "puntos.mp4", log=log)
    write_atomic(md / "salida.json", json.dumps({"dir": str(d), "signature": sig, "t": time.time()}, ensure_ascii=False))
    return msg


def _ligero(md: MatchDir, redo: bool, log) -> str:
    from padel.share import make_light

    return "" if not redo and _done(md, "ligero") else make_light(md, log)


RUN = {"ingest": _ingest, "pista": _pista, "jugadores": _jugadores, "puntos": _puntos, "identidad": _identidad,
       "bola": _bola, "bola_puntos": _bola_puntos, "video": _video, "ligero": _ligero}
READS_VIDEO = {"ingest", "jugadores", "bola", "bola_puntos", "video"}
MARK = "@@"                      # marca de las líneas que el proceso le manda a la cola


@contextmanager
def _alone(md: MatchDir, wait: float = 5):
    """Dos programas abiertos a la vez no pueden analizar el mismo partido: se pisarían los archivos. Se espera un poco
    por si el otro se está cerrando; el candado lo suelta el sistema aunque el proceso muera de golpe."""
    with open(md / ".analizando", "w") as f:
        limit = time.monotonic() + wait
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > limit:
                    raise RuntimeError("este partido ya se está analizando en otra ventana: espera a que acabe")
                time.sleep(.2)
        yield


def run_step(md: MatchDir, step: str, redo: bool) -> int:
    """Lo que ejecuta `padel paso`: un paso, con el progreso por la salida estándar."""
    _die_with_parent()
    say = lambda kind, m: print(f"{MARK}{kind} {str(m).strip()}", flush=True)
    try:
        if step in READS_VIDEO:
            lost = missing(md.match.video)
            if lost and (redo or not _done(md, step)):
                raise FileNotFoundError("no encuentro " + ", ".join(p.name for p in lost)
                                        + ". Conecta el disco o usa «Buscar los vídeos»")
        with _alone(md):
            say("ok", RUN[step](md, redo, lambda m: say("log", m)) or "")
        return 0
    except NeedsUser as e:
        say("usuario", e)
        return 3
    except Exception as e:
        import traceback

        traceback.print_exc()
        say("error", _explain(e))
        return 1


def _explain(e: Exception) -> str:
    txt = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    if "out of memory" in str(e).lower():
        return "la tarjeta gráfica se ha quedado sin memoria: cierra otros programas que la usen y reinténtalo"
    if isinstance(e, (RuntimeError, ValueError, FileNotFoundError)):
        return txt
    return f"{type(e).__name__}: {txt}"


def _die_with_parent() -> None:
    """Si la aplicación se cierra (aunque sea de golpe), este proceso y sus ffmpeg se paran."""
    if not os.environ.get("PADEL_PARENT"):
        return
    if os.environ["PADEL_PARENT"] != str(os.getppid()):        # se ha cerrado mientras este proceso arrancaba
        raise SystemExit(1)

    def watch():
        parent = os.getppid()
        while os.getppid() == parent:
            time.sleep(1)
        os.killpg(os.getpgid(0), signal.SIGKILL)
    if os.getpgid(0) == os.getpid():          # solo si es su propio grupo: nunca matar la terminal del usuario
        threading.Thread(target=watch, daemon=True).start()


# ── cola ────────────────────────────────────────────────────────────
@dataclass(eq=False)
class Job:
    md: MatchDir
    steps: list[str]
    redo: bool
    step: str | None = None
    msg: str = ""
    pct: float | None = None
    t0: float = 0.0                       # cuándo salió el primer porcentaje de este paso, y cuál era
    pct0: float = 0.0
    finished: set = field(default_factory=set)
    cancelled: bool = False
    proc: subprocess.Popen | None = None

    def begin(self, step: str) -> None:
        self.step, self.msg, self.pct, self.t0, self.pct0 = step, "", None, 0.0, 0.0

    def log(self, line: str) -> None:
        self.msg = line
        m = re.search(r"(\d+(?:\.\d+)?)\s*%", line)
        n = re.search(r"(\d+)\s*/\s*(\d+)", line)
        if m:
            p = float(m[1])
        elif n and int(n[2]):
            p = 100 * int(n[1]) / int(n[2])
        else:
            return
        self.pct = round(min(100.0, p), 1)
        if not self.t0:
            self.t0, self.pct0 = time.monotonic(), self.pct

    def eta(self) -> float | None:
        if not self.t0 or self.pct is None or self.pct - self.pct0 < 1:
            return None
        return round((time.monotonic() - self.t0) * (100 - self.pct) / (self.pct - self.pct0))


_cv = threading.Condition(threading.RLock())
_queue: list[Job] = []
_current: Job | None = None
_worker: threading.Thread | None = None


def _job_of(mid: str) -> tuple[Job | None, bool]:
    """(trabajo de este partido, si está esperando turno)."""
    with _cv:
        if _current and _current.md.id == mid:
            return _current, False
        return next(((j, True) for j in _queue if j.md.id == mid), (None, False))


def busy_with() -> str | None:
    with _cv:
        job = _current or next(iter(_queue), None)        # entre un trabajo y el siguiente también hay trabajo
        return job.md.id if job else None


def start(md: MatchDir, steps: list[str] | None = None, redo: bool = False) -> bool:
    """Pone en la cola los pasos indicados (por defecto, los automáticos); False si este partido ya está en ella."""
    global _worker
    if WEB:
        raise ValueError("esto se hace con el programa del ordenador")
    steps = [k for k, _ in STEPS if k in (steps or AUTO)]
    if not steps:
        raise ValueError("no hay ningún paso con ese nombre")
    with _cv:
        if _job_of(md.id)[0]:
            return False
        _queue.append(Job(md, steps, redo))
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work, daemon=True, name="cola")
            _worker.start()
        _cv.notify_all()
    return True


def cancel(mid: str) -> bool:
    with _cv:
        job, waiting = _job_of(mid)
        if not job:
            return False
        job.cancelled = True
        if waiting:
            _queue.remove(job)
        elif job.proc:
            _kill(job.proc)
    return True


def stop_all() -> None:
    """Al cerrar la aplicación."""
    with _cv:
        _queue.clear()
        if _current:
            _current.cancelled = True
            if _current.proc:
                _kill(_current.proc)


def _kill(proc: subprocess.Popen) -> None:
    """Para el proceso y todo lo que haya lanzado (ffmpeg); a los 5 s, a la fuerza."""
    def go(sig):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
    go(signal.SIGTERM)

    def force():
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            pass
        go(signal.SIGKILL)
    threading.Thread(target=force, daemon=True).start()


def _work() -> None:
    global _current
    while True:
        with _cv:
            while not _queue:
                _cv.wait()
            _current = _queue.pop(0)
        try:
            _run_job(_current)
        except Exception as e:           # la cola no se puede morir por un partido
            import traceback

            traceback.print_exc()
            if _current.step:
                try:
                    _save_step(_current.md, _current.step, "error", _explain(e))
                except OSError:              # disco lleno: no se puede ni apuntar el fallo, pero los demás siguen
                    traceback.print_exc()
        finally:
            with _cv:
                _current = None


def free_memory_mb() -> int:
    """Memoria que se puede usar sin tirar de swap."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return MEMORY_MAX_MB + MEMORY_KEEP_MB


def _memory_limit() -> int:
    """MB que puede usar el próximo paso; 0 si no hay bastante para arrancar."""
    mb = min(MEMORY_MAX_MB, free_memory_mb() - MEMORY_KEEP_MB)
    return mb if mb >= MEMORY_MIN_MB else 0


@lru_cache(maxsize=1)
def _can_limit() -> bool:
    try:
        return subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=100M", "true"],
                              capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _limiter(mb: int) -> list[str]:
    """Lo que va delante de la orden: tope de memoria y swap (si systemd funciona) y prioridad baja."""
    nice = ["nice", "-n", "10"] if shutil.which("nice") else []
    if not _can_limit():
        return nice
    return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mb}M", "-p", f"MemorySwapMax={SWAP_MAX_MB}M", *nice]


def _run_job(job: Job) -> None:
    for k in job.steps:
        if job.cancelled:
            return
        # lo ya hecho ni se lanza (arrancar un proceso para nada cuesta un par de segundos)
        if not job.redo and status(MatchDir(job.md.id))["steps"][k]["state"] == "en cola" and _skip(job.md, k):
            job.finished.add(k)
            continue
        with _cv:
            if job.cancelled:
                return
            job.begin(k)
        mb = _memory_limit()
        if not mb:
            _save_step(job.md, k, "error", f"quedan solo {free_memory_mb() / 1000:.1f} GB de memoria libre: cierra otros "
                       "programas y reinténtalo (así el ordenador no se cuelga)")
            return
        _save_step(job.md, k, "en curso")
        cmd = [*_limiter(mb), sys.executable, "-m", "padel.cli", "paso", job.md.id, k, *(["--redo"] if job.redo else [])]
        env = {**os.environ, "PADEL_PARENT": str(os.getpid()), "PADEL_DATA": str(DATA_DIR), "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                errors="replace", start_new_session=True, env=env)
        with _cv:
            job.proc = proc
            if job.cancelled:
                _kill(proc)
        result, tail = None, []
        try:
            with open(job.md / "registro.log", "a") as reg:
                reg.write(f"\n── {time.strftime('%Y-%m-%d %H:%M:%S')} {k}\n")
                for line in proc.stdout:
                    kind, _, txt = line.strip().partition(" ")
                    if kind == MARK + "log":
                        job.log(txt)
                    elif kind.startswith(MARK):
                        result = (kind[len(MARK):], txt)
                    elif line.strip():
                        reg.write(line)
                        tail = (tail + [line.strip()])[-5:]
        except BaseException:                # disco lleno…: que no siga trabajando sin nadie que lo mire
            _kill(proc)
            proc.wait()
            raise
        code = proc.wait()
        if k == "video" and code:
            _tidy(job.md)
        with _cv:
            job.proc = None
        if job.cancelled:
            _save_step(job.md, k, "cancelado", "lo has parado tú")
            return
        if code == 0 and result and result[0] == "ok":
            _save_step(job.md, k, "hecho", result[1])
            job.finished.add(k)
        elif result and result[0] == "usuario":
            _save_step(job.md, k, "pendiente", result[1])
            return
        else:
            why = result[1] if result else "se ha quedado sin memoria: cierra otros programas y reinténtalo" if code in (-9, 137) else \
                (tail[-1] if tail else f"código {code}")
            _save_step(job.md, k, "error", why)
            return


def _tidy(md: MatchDir) -> None:
    """Lo que deja a medias un montaje parado o fallido puede ocupar varios GB junto al vídeo original."""
    from padel.render.cut import _clean_stale

    try:
        for d in {output_dir(md), md / "resultados"}:
            _clean_stale(d)
    except (OSError, ValueError):            # disco desconectado: se limpia al volver a montarlo
        pass


def _skip(md: MatchDir, k: str) -> bool:
    return _done(md, k) and not (k == "jugadores" and stale(md))


# ── partido nuevo ───────────────────────────────────────────────────
def new_match(videos: list[Path], video_id: str) -> MatchDir:
    """Partido nuevo con uno o varios archivos (en el orden en que se grabaron)."""
    from padel.video import write_concat

    md = MatchDir(video_id)
    if not (md / "match.json").exists():
        md.root.mkdir(parents=True, exist_ok=True)
        video = videos[0].resolve() if len(videos) == 1 else write_concat(videos, md / "videos.ffconcat")
        md.save_match(Match(video=str(video)))
    return md
