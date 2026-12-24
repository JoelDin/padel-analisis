"""Detección de personas con pose (YOLO11-pose) y su posición en la pista en metros.

Tres pasadas por frame (cuatro con un gran angular), leyendo el ORIGINAL (1080p, decodificado en GPU):
- imagen completa reducida a 720p (modelo m): jugadores del lado cercano;
- mitad lejana recortada y ampliada x2 (modelo x): los del fondo que están en la red;
- franja del fondo lejano ampliada x3 (modelo x): el sacador y los que restan al fondo, que miden
  ~40 px, están detrás de la red y la malla y a menudo van de oscuro contra la pared oscura;
- con un gran angular, la zona de la red del lado cercano ampliada (modelo m): en la imagen reducida, el que está en
  la red sale tan pequeño que se perdía en 1 de cada 4 fotogramas.
Se guarda todo (también la gente de fuera de la pista); el filtrado y la identidad van después.
Coordenadas de imagen en píxeles del proxy (1280 de ancho, el alto según la proporción), igual que la calibración.
"""

import ctypes
import json
import queue
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from padel.config import write_atomic
from padel.perception.tables import PLAYER_COLS, empty, write_parquet
from padel.video import input_args

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
NEAR_MODEL, FAR_MODEL = "yolo11m-pose.pt", "yolo11x-pose.pt"
ANALYSIS_FPS = 7.5
BATCH = 8              # con 16 no va más rápido y ocupa 1 GB más en la GPU y 0,15 GB más de RAM
# recortes de la mitad lejana: (rango de y en metros, ampliación, lote)
FAR_CROPS = [((9.5, 21.5), 2.0, 16), ((15.5, 21.5), 3.0, 8)]
NET_CROP = ((4.5, 10.5), 1.5, 8)
NET_WIDTH = 470        # la pista a la altura de y=7 mide menos que esto (en píxeles del proxy) solo con gran angular: 410; el resto, 525-700
PROXY_W = 1280
L_ANKLE, R_ANKLE = 15, 16
REF_W = 2304           # la ampliación del fondo es para vídeos hasta este ancho; con más (2.7K) se amplía menos: ve lo mismo y va 1,5 veces más rápido
MAX_SIDE = 3200        # tope del lado largo de un recorte ampliado (con una calibración disparatada no cabría en la GPU)
PROGRESS_S = 3.0       # cada cuánto se dice por dónde va
STALE_PX = 40          # si la calibración mueve los recortes del fondo más que esto, hay que volver a detectar


def foot_points(boxes: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Punto de apoyo: media de los tobillos si se ven, si no el centro del borde inferior de la caja."""
    feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)
    ank = kps[:, [L_ANKLE, R_ANKLE]]
    ok = (ank[:, :, 2] > 0.5).all(axis=1)
    feet[ok] = ank[ok, :, :2].mean(axis=1)
    return feet


def to_court(pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 2), np.float32)
    return cv2.perspectiveTransform(pts[None].astype(np.float32), H)[0]


def crop_box(H: np.ndarray, src_w: int, src_h: int, y_range: tuple[float, float]) -> tuple[int, int, int, int]:
    """Caja (en píxeles del original) que cubre la franja de pista y_range (metros) más margen para las cabezas."""
    Hinv = np.linalg.inv(H)
    corners = np.float32([[-1.5, y_range[0]], [11.5, y_range[0]], [-1.5, y_range[1]], [11.5, y_range[1]]])
    img = cv2.perspectiveTransform(corners[None], Hinv)[0] * (src_w / PROXY_W)
    x0, x1 = img[:, 0].min(), img[:, 0].max()
    y0, y1 = img[:, 1].min(), img[:, 1].max()
    head = 65 * src_h / 1080 * 1.4                 # una persona al fondo mide ~65 px en 1080p, más margen
    x0, x1 = max(0, x0 - 20), min(src_w, x1 + 20)
    y0, y1 = max(0, y0 - head), min(src_h, y1 + 10)
    return int(x0), int(y0), int(x1), int(y1)


def load_yolo(name: str):
    """Modelo de models/<name>; la primera vez se descarga solo (hace falta internet)."""
    from ultralytics import YOLO

    path = MODEL_DIR / name
    MODEL_DIR.mkdir(exist_ok=True)
    fresh = not path.exists()
    try:
        return YOLO(path)
    except Exception as e:
        if fresh:
            path.unlink(missing_ok=True)       # que una descarga a medias no se dé por buena la próxima vez
            raise RuntimeError(f"no se pudo descargar el modelo {name}: ¿hay internet? También puedes bajarlo de "
                               f"https://github.com/ultralytics/assets/releases y dejarlo en {MODEL_DIR}") from e
        raise RuntimeError(f"el modelo {path} está dañado: bórralo y se volverá a descargar") from e


def _fp16() -> dict:
    """Media precisión en la GPU (el argumento ha cambiado de nombre entre versiones de ultralytics)."""
    import torch
    from ultralytics.cfg import DEFAULT_CFG_DICT

    if not torch.cuda.is_available():
        return {}
    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


def _decode(cmd: list[str], size: int, err):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0)
    try:
        while True:
            buf, n = bytearray(size), 0
            view = memoryview(buf)
            while n < size and (k := proc.stdout.readinto(view[n:])):
                n += k
            if n < size:
                break
            yield buf
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, "ffmpeg")
    finally:
        proc.kill()
        proc.stdout.close()
        proc.wait()


def _frames(video: str, w: int, h: int, fps: float, until: float | None = None):
    """Fotogramas BGR del original a `fps`. Se decodifica en la GPU (NVDEC) y solo se bajan a memoria los
    fotogramas que se van a usar; si la GPU no puede con el vídeo, se decodifica con el procesador. Si ffmpeg
    falla a mitad se lanza un error: un partido a medias no se puede dar por bueno."""
    lim = ["-t", f"{until:.2f}"] if until else []
    tail = ["-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24"]
    # un hilo: con más, cada uno guarda sus fotogramas y ffmpeg pasa de 0,3 a 0,9 GB en 2.7K sin ir más rápido
    ways = [(["-threads", "1", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda"], f"fps={fps},hwdownload,format=nv12|p010le"),
            (["-threads", "4"], f"fps={fps}")]
    i = 0
    for n, (hw, vf) in enumerate(ways):
        with tempfile.TemporaryFile("w+") as err:
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *hw, *lim, *input_args(video),
                   *tail[:2], "-filter_threads", "1", "-threads", "1", "-vf", vf, *tail[2:], "-"]
            try:
                for buf in _decode(cmd, w * h * 3, err):
                    yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                    i += 1
                return
            except subprocess.CalledProcessError as e:
                if i == 0 and n + 1 < len(ways):         # no llegó a dar ni uno: sin GPU o formato que no admite
                    continue
                err.seek(0)
                msg = [x for x in err.read().strip().splitlines() if x]
                where = f" en el minuto {i / fps / 60:.1f}" if i else ""
                raise RuntimeError(f"no se pudo leer el vídeo{where}: {msg[-1] if msg else f'ffmpeg salió con {e.returncode}'}") from e


def _dets(result, scale: float, offset: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cajas, confianzas y keypoints en píxeles del proxy."""
    if result.boxes is None or len(result.boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 17, 3))
    b = result.boxes.xyxy.cpu().numpy() * scale
    b[:, [0, 2]] += offset[0]
    b[:, [1, 3]] += offset[1]
    k = result.keypoints.data.cpu().numpy().copy()
    k[:, :, :2] = k[:, :, :2] * scale + np.array(offset)
    return b, result.boxes.conf.cpu().numpy(), k


def _prefetch(it, size: int):
    """Recorre `it` en otro hilo con hasta `size` elementos por delante: mientras la GPU mira unos fotogramas,
    se van leyendo y recortando los siguientes. Los errores del hilo salen aquí."""
    q: queue.Queue = queue.Queue(maxsize=size)
    stop = threading.Event()

    def put(x) -> bool:
        while not stop.is_set():
            try:
                q.put(x, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def work():
        try:
            for x in it:
                if not put((x, None)):
                    break
            else:
                put((None, StopIteration()))
        except BaseException as e:
            put((None, e))
        finally:
            it.close()
    th = threading.Thread(target=work, daemon=True)
    th.start()
    try:
        while True:
            x, e = q.get()
            if isinstance(e, StopIteration):
                return
            if e is not None:
                raise e
            yield x
    finally:
        stop.set()
        th.join(timeout=5)


def crops_for(H: np.ndarray) -> list[tuple[tuple[float, float], float, int]]:
    """Las franjas de pista que hay que mirar ampliadas con esta cámara."""
    a, b = cv2.perspectiveTransform(np.float32([[[0, 7], [10, 7]]]), np.linalg.inv(H))[0]
    return FAR_CROPS + [NET_CROP] * bool(np.linalg.norm(b - a) < NET_WIDTH)


def far_crops(H: np.ndarray, w: int, h: int) -> list[tuple[tuple[int, int, int, int], float, int, tuple[float, float]]]:
    """(caja, ampliación, lote, franja) de cada recorte; error claro si la calibración los saca de
    la imagen (en vez de fallar a mitad o quedarse sin los jugadores del fondo)."""
    out = []
    for yr, scale, bs in crops_for(H):
        x0, y0, x1, y1 = box = crop_box(H, w, h, yr)
        if x1 - x0 < 0.05 * w or y1 - y0 < 16:
            raise ValueError("la calibración pone el fondo de la pista fuera de la imagen: corrígela en la pestaña Pista")
        out.append((box, min(scale * min(1.0, REF_W / w), MAX_SIDE / max(x1 - x0, y1 - y0)), bs, yr))
    return out


def _trim() -> None:
    """Devuelve al sistema la memoria que Python ya ha soltado (glibc se la queda «por si acaso»: aquí, cientos de MB)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):          # no es Linux con glibc
        pass


def _dedupe(feet: np.ndarray, confs: np.ndarray, src: np.ndarray) -> np.ndarray:
    """Misma persona vista en varias pasadas (pies a menos de 15 px): nos quedamos la más segura."""
    keep = np.ones(len(feet), bool)
    for p in range(len(feet)):
        for q in range(p + 1, len(feet)):
            if keep[p] and keep[q] and src[p] != src[q] and np.linalg.norm(feet[p] - feet[q]) < 15:
                keep[q if confs[q] < confs[p] else p] = False
    return keep


def detect_players(video: str, meta: dict, court_json: Path, out: Path, progress=print,
                   until: float | None = None) -> pd.DataFrame:
    import torch

    W, Hh = meta["width"], meta["height"]
    H = np.array(json.loads(court_json.read_text())["H_img_to_court"])
    crops = far_crops(H, W, Hh)
    to_proxy = PROXY_W / W
    proxy = (PROXY_W, int(round(Hh * to_proxy)))
    total = max(1, int(min(until or meta["duration"], meta["duration"]) * ANALYSIS_FPS))
    progress(f"0/{total} fotogramas (0%)")
    if not torch.cuda.is_available():
        progress("sin tarjeta gráfica NVIDIA: va a tardar muchísimo")
    near, far, fp16 = load_yolo(NEAR_MODEL), load_yolo(FAR_MODEL), _fp16()
    limit: dict[int, int] = {}                 # lote máximo que cabe en la GPU en cada pasada

    def predict(model, which: int, imgs, bs, **kw):
        res, k = [], 0
        while k < len(imgs):
            n = min(bs, limit.get(which, bs))
            try:
                res += model.predict(imgs[k:k + n], classes=[0], verbose=False, **fp16, **kw)
                k += n
            except torch.cuda.OutOfMemoryError:
                if n == 1:
                    raise RuntimeError("no hay memoria libre en la tarjeta gráfica: cierra otros programas que la "
                                       "usen (juegos, edición de vídeo) y vuelve a intentarlo") from None
                limit[which] = n // 2          # hay otro programa usándola: de menos en menos
                torch.cuda.empty_cache()
        return res

    def prepared():
        """Lo que mira cada modelo, ya reducido o ampliado: el fotograma entero no hace falta guardarlo."""
        frames = _frames(video, W, Hh, ANALYSIS_FPS, until)
        try:
            for i, f in frames:
                yield i, [cv2.resize(f, proxy, interpolation=cv2.INTER_AREA)] + [
                    cv2.resize(f[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
                    for (x0, y0, x1, y1), sc, _, _ in crops]
        finally:
            frames.close()

    cols: dict[str, list] = {c: [] for c in PLAYER_COLS}
    chunks: list[pd.DataFrame] = []

    def pack():
        if cols["t"]:
            chunks.append(pd.DataFrame(cols).astype({c: t for c, t in PLAYER_COLS.items() if t != "object"}))
            for v in cols.values():
                v.clear()

    def flush(batch):
        dets = [[_dets(r, 1.0, (0, 0)) for r in
                 predict(near, 0, [im[0] for _, im in batch], BATCH, imgsz=1280, conf=0.25)]]
        for c, ((x0, y0, _, y1), sc, bs, (y_min, _)) in enumerate(crops, 1):
            net = y_min < 9                                        # la red del lado cercano: solo los de este lado
            imgs = [im[c] for _, im in batch]
            imgsz = (max(imgs[0].shape[:2]) + 31) // 32 * 32       # sin volver a reducir el recorte
            res = []
            for r in predict(near if net else far, c, imgs, bs, imgsz=imgsz, conf=0.25 if net else 0.1):
                b, cf, k = _dets(r, to_proxy / sc, (x0 * to_proxy, y0 * to_proxy))
                # solo personas enteras de su franja (los que salen cortados por abajo son de otra franja)
                y = to_court(foot_points(b, k), H)[:, 1]
                ok = (b[:, 3] < y1 * to_proxy - 3) & (y > y_min - 0.5) & (y < (10 if net else np.inf))
                res.append((b[ok], cf[ok], k[ok]))
            dets.append(res)
        for n, (i, _) in enumerate(batch):
            parts = [d[n] for d in dets]
            boxes, confs, kps = (np.concatenate([p[j] for p in parts]) for j in range(3))
            src = np.repeat(np.arange(len(parts)), [len(p[0]) for p in parts])
            feet = foot_points(boxes, kps)
            court = to_court(feet, H)
            for j in np.flatnonzero(_dedupe(feet, confs, src)):
                row = (i / ANALYSIS_FPS, float(confs[j]), int(src[j]), *map(float, boxes[j]), *map(float, feet[j]),
                       *map(float, court[j]), kps[j].astype(np.float16).tobytes())
                for c, v in zip(PLAYER_COLS, row):
                    cols[c].append(v)
        if len(cols["t"]) > 20_000:
            pack()                     # en listas de Python ocupan diez veces más

    batch, last, n = [], time.monotonic(), 0
    frames = _prefetch(prepared(), BATCH // 2)
    try:
        for i, ims in frames:
            batch.append((i, ims))
            n = i + 1
            if len(batch) == BATCH:
                flush(batch)
                batch = []
                if time.monotonic() - last >= PROGRESS_S:
                    last = time.monotonic()
                    _trim()
                    progress(f"{n}/{total} fotogramas ({min(99, 100 * n // total)}%)")
    finally:
        frames.close()
    if batch:
        flush(batch)
    if total - n > max(3 * ANALYSIS_FPS, 0.01 * total):       # el disco se ha desconectado: ffmpeg acaba sin error
        raise RuntimeError(f"el vídeo se corta en el minuto {n / ANALYSIS_FPS / 60:.1f} de "
                           f"{total / ANALYSIS_FPS / 60:.1f}: el archivo está incompleto o dañado")
    pack()
    df = pd.concat(chunks, ignore_index=True) if chunks else empty(PLAYER_COLS)
    if not len(df):
        raise RuntimeError("no se ha visto a ningún jugador en todo el vídeo: ¿es un partido de pádel?")
    # dónde se buscó a los del fondo: si luego cambia la calibración, se sabe si hay que repetirlo
    write_parquet(df, out)
    write_atomic(out.with_name("players_crops.json"), json.dumps([c[0] for c in crops]))
    progress(f"{n}/{n} fotogramas (100%)")
    return df


def stale(md) -> bool:
    """¿Se detectó a los jugadores con una calibración que pone el fondo de la pista en otro sitio? Al
    corregir la calibración los pies se recolocan solos, pero los recortes ampliados del fondo se hicieron
    donde decía la calibración vieja: los de atrás se pierden."""
    p, c = md / "players_crops.json", md / "court.json"
    if not p.exists() or not c.exists():
        return False
    try:
        meta = json.loads((md / "meta.json").read_text())
        old = np.array(json.loads(p.read_text()), float)
        H = np.array(json.loads(c.read_text())["H_img_to_court"])
        now = np.array([crop_box(H, meta["width"], meta["height"], yr) for yr, _, _ in crops_for(H)], float)
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError):       # fichero que falta o a medias: no se sabe
        return False
    return now.shape != old.shape or bool(np.abs(now - old).max() > STALE_PX)


def keypoints(kp_bytes: bytes) -> np.ndarray:
    return np.frombuffer(kp_bytes, dtype=np.float16).reshape(17, 3).astype(np.float32)
