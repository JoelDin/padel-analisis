"""Calibración de la pista: homografía imagen (proxy: 1280x720 en 16:9, 1280x960 en 4:3) → metros.

Pista en metros: x de 0 a 10 (izquierda→derecha vista desde la cámara), y de 0 (fondo cercano a la cámara)
a 20 (fondo lejano), red en y=10, líneas de saque a 6,95 m de la red.

La calibración automática no necesita otros partidos: busca en la imagen la línea de saque cercana y la
central (que acaba justo en la T lejana), y ajusta una cámara completa (focal y posición) para que esas
líneas, la de saque lejana, la cinta blanca de la red y su pie caigan sobre lo que se ve. Si algo no encaja
no se guarda nada (`auto_calibrate` devuelve None) y hay que marcar los puntos en la web del partido: con
una calibración mala, quién saca y los puntos salen mal sin que se note.
"""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from padel.config import MatchDir, write_atomic
from padel.perception.tables import read_players, write_parquet
from padel.video import proxy_size, proxy_size_of, seek_input

COURT_POINTS = {
    "fondo_lejano_izq": (0, 20), "fondo_lejano_der": (10, 20),
    "saque_lejano_izq": (0, 16.95), "saque_lejano_T": (5, 16.95), "saque_lejano_der": (10, 16.95),
    "red_izq": (0, 10), "red_centro": (5, 10), "red_der": (10, 10),
    "saque_cercano_izq": (0, 3.05), "saque_cercano_T": (5, 3.05), "saque_cercano_der": (10, 3.05),
    "fondo_cercano_izq": (0, 0), "fondo_cercano_der": (10, 0),
}
# puntos en alto (x, y, z en metros), opcionales: con ellos se sabe dónde están las paredes y la red en la
# imagen (cámara completa, no solo el suelo). Medidas reglamentarias: red 0,88 m en el centro y 0,92 m en
# los postes; cristales de fondo de 3 m; los laterales, 3 m en los 2 primeros metros desde el fondo, después
# un escalón de 2 m hasta los 4 m, y el resto malla metálica.
HEIGHT_POINTS = {
    "red_arriba_izq": (0, 10, 0.92), "red_arriba_centro": (5, 10, 0.88), "red_arriba_der": (10, 10, 0.92),
    "cristal_fondo_lejano_arriba_izq": (0, 20, 3.0), "cristal_fondo_lejano_arriba_der": (10, 20, 3.0),
    "cristal_lateral_lejano_escalon_izq": (0, 18, 3.0), "cristal_lateral_lejano_escalon_der": (10, 18, 3.0),
    "cristal_lateral_lejano_fin_izq": (0, 16, 2.0), "cristal_lateral_lejano_fin_der": (10, 16, 2.0),
}
# contornos de cristales y red en 3D (para dibujarlos)
WALLS = [
    [(0, 20, 0), (0, 20, 3), (10, 20, 3), (10, 20, 0)],                                  # fondo lejano
    [(0, 0, 0), (0, 0, 3), (10, 0, 3), (10, 0, 0)],                                      # fondo cercano
    [(0, 20, 3), (0, 18, 3), (0, 18, 2), (0, 16, 2), (0, 16, 0)],                        # laterales lejanos
    [(10, 20, 3), (10, 18, 3), (10, 18, 2), (10, 16, 2), (10, 16, 0)],
    [(0, 0, 3), (0, 2, 3), (0, 2, 2), (0, 4, 2), (0, 4, 0)],                             # laterales cercanos
    [(10, 0, 3), (10, 2, 3), (10, 2, 2), (10, 4, 2), (10, 4, 0)],
    [(0, 10, 0), (0, 10, 0.92), (5, 10, 0.88), (10, 10, 0.92), (10, 10, 0)],            # red
]
LINES = [((0, 0), (10, 0)), ((0, 20), (10, 20)), ((0, 0), (0, 20)), ((10, 0), (10, 20)), ((0, 3.05), (10, 3.05)),
         ((0, 16.95), (10, 16.95)), ((5, 3.05), (5, 16.95)), ((0, 10), (10, 10))]
W, H = 1280, 720     # tamaño por defecto (16:9); cada partido usa el suyo (video.proxy_size)


def _frame_at(src: list[str], w: int, h: int) -> np.ndarray | None:
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", *src, "-map", "0:v:0", "-frames:v", "1",
                          "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3) if len(raw) == w * h * 3 else None


def background(md: MatchDir, n: int = 25) -> np.ndarray:
    """Mediana de fotogramas repartidos por el vídeo: la pista sin jugadores → data/<id>/background.jpg.
    Salen del proxy o, si no está, del vídeo original."""
    p = md / "background.jpg"
    meta = json.loads((md / "meta.json").read_text())
    dur, (w, h) = meta["duration"], proxy_size(meta)
    old = cv2.imread(str(p)) if p.exists() else None
    if old is not None and old.shape == (h, w, 3):       # dañado o de otro tamaño: se rehace
        return old
    proxy, margin = md / "proxy.mp4", min(120, dur * 0.1)
    times = np.linspace(margin, dur - margin, n)
    src = [["-ss", f"{t:.2f}", "-i", str(proxy)] if proxy.exists() else seek_input(md.match.video, float(t)) for t in times]
    with ThreadPoolExecutor(4) as ex:
        frames = [f for f in ex.map(lambda a: _frame_at(a, w, h), src) if f is not None]
    if not frames:
        raise RuntimeError("no se pudo leer ningún fotograma del vídeo para sacar la foto de la pista")
    # por franjas: la mediana de 25 fotogramas enteros ocupa varios cientos de MB
    bg = np.concatenate([np.median(np.stack([f[y:y + 120] for f in frames]), axis=0).astype(np.uint8)
                         for y in range(0, h, 120)])
    _imwrite(p, bg)
    return bg


def _imwrite(p, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(p.suffix, img)
    if not ok:
        raise RuntimeError(f"no se pudo guardar {p.name}")
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_bytes(buf.tobytes())
    tmp.replace(p)


def project(P, xyz) -> np.ndarray:
    """Puntos 3D de la pista (metros) → píxeles del proxy con la matriz de cámara P (3x4)."""
    X = np.c_[np.asarray(xyz, float), np.ones(len(xyz))]
    u = X @ np.asarray(P).T
    return u[:, :2] / u[:, 2:3]


def camera(img_pts: np.ndarray, world: np.ndarray) -> np.ndarray:
    """Matriz de cámara P (3x4) por DLT a partir de puntos 3D no coplanarios (suelo + puntos en alto)."""
    A = []
    for (u, v), (x, y, z) in zip(img_pts, world):
        A.append([x, y, z, 1, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u])
        A.append([0, 0, 0, 0, x, y, z, 1, -v * x, -v * y, -v * z, -v])
    P = np.linalg.svd(np.asarray(A, float))[2][-1].reshape(3, 4)
    return P / np.linalg.norm(P[2, :3])


def _segments(pts3d, n=20):
    pts = []
    for a, b in zip(pts3d[:-1], pts3d[1:]):
        pts += [[a[i] + (b[i] - a[i]) * t for i in range(3)] for t in np.linspace(0, 1, n)]
    return pts


def draw(img: np.ndarray, H_img_to_court, color=(0, 0, 255), P=None) -> np.ndarray:
    Hi = np.linalg.inv(np.asarray(H_img_to_court))
    out = img.copy()
    for a, b in LINES:
        pts = np.float32([[a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t] for t in np.linspace(0, 1, 40)])
        cv2.polylines(out, [cv2.perspectiveTransform(pts[None], Hi)[0].astype(np.int32)], False, color, 2)
    if P is not None:
        for w in WALLS:
            cv2.polylines(out, [project(P, _segments(w)).astype(np.int32)], False, (255, 200, 0), 2)
    return out


# ── calibración automática ──────────────────────────────────────────
TAPE_Z = 0.875                  # altura del centro de la cinta blanca de la red (0,88 m menos media cinta)
T_NEAR, T_FAR = (5, 3.05, 0), (5, 16.95, 0)
# lo que se busca: nombre, extremos (m) y mapa de crestas en el que tiene que aparecer
FEATURES = [("saque_cercano", (0.3, 3.05, 0), (9.7, 3.05, 0), "h"), ("centro", T_NEAR, T_FAR, "v"),
            ("saque_lejano", (0.3, 16.95, 0), (9.7, 16.95, 0), "fina"),
            ("red_arriba", (0.3, 10, TAPE_Z), (9.7, 10, TAPE_Z), "h"), ("red_pie", (0.3, 10, 0), (9.7, 10, 0), "oscura")]
# cámara: focal (en anchos de imagen), posición x, y, z (m; y<0 = detrás del fondo cercano), guiñada, cabeceo, alabeo
CAM_LO = np.array([0.25, -2, -12, 1.0, -0.6, -0.2, -0.15])
CAM_HI = np.array([1.5, 12, -0.2, 8, 0.6, 0.9, 0.15])
CAM_SCALE = [100, 1, 1, 1, 0.1, 0.1, 0.1]


def _ridges(img: np.ndarray) -> dict[str, np.ndarray]:
    """Crestas: píxeles más claros (u oscuros) que LOS DOS lados a pocos píxeles; así una línea pintada
    destaca y el borde de una pared o de un cristal, no."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 0.8).astype(np.float32)

    def ridge(g, axis, w=5):
        return (g - np.maximum(np.roll(g, w, axis), np.roll(g, -w, axis))).clip(0, 40)
    return {"h": ridge(g, 0), "fina": ridge(g, 0, 3), "v": ridge(g, 1), "oscura": ridge(-g, 0)}


def _pose(p: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Matriz de cámara P (3x4) de los 7 parámetros: píxeles cuadrados y centro óptico en el de la imagen."""
    f, x, y, z, yaw, pit, rol = p
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pit), np.sin(pit), np.cos(rol), np.sin(rol)
    fwd, right = np.array([sy * cp, cy * cp, -sp]), np.array([cy, -sy, 0.0])
    down = np.cross(fwd, right)
    R = np.stack([cr * right + sr * down, -sr * right + cr * down, fwd])
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
    return K @ np.c_[R, -R @ np.array([x, y, z])]


def _project_front(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Como `project`, pero sin dividir por cero con lo que queda detrás de la cámara."""
    u = np.c_[X, np.ones(len(X))] @ P.T
    return u[:, :2] / np.where(u[:, 2:] > 1e-3, u[:, 2:], 1e-3)


def _profiles(R: dict, P: np.ndarray, a, b, key: str, rad: float, n: int = 160):
    """Mapa de crestas en perpendicular a la línea a–b (m) proyectada: (desplazamientos, valores (n, k),
    puntos 3D, puntos de imagen, normales, cuáles caen dentro de la imagen)."""
    a, b = np.array(a, float), np.array(b, float)
    X = a + (b - a) * np.linspace(0, 1, n)[:, None]
    q = _project_front(P, X)
    d = np.gradient(q, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9
    nr = np.c_[-d[:, 1], d[:, 0]]
    nr *= np.where((nr[:, 0] if key == "v" else nr[:, 1]) < 0, -1, 1)[:, None]
    o = np.arange(-rad, rad + 0.01, 0.5)
    g = (q[:, None] + o[None, :, None] * nr[:, None]).astype(np.float32)
    v = cv2.remap(R[key], g[..., 0], g[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    h, w = R[key].shape
    inside = (q[:, 0] > 2) & (q[:, 0] < w - 3) & (q[:, 1] > 2) & (q[:, 1] < h - 3)
    return o, v, X, q, nr, inside


def _evidence(R: dict, P: np.ndarray, rad: float = 2) -> dict[str, float]:
    """Cuánto se ve (0–1) cada línea donde la cámara P dice que está. `fin_dentro` y `fin_fuera`: la línea
    central tiene que verse hasta la T lejana y dejar de verse justo después (es lo que impide tomar la
    cinta de la red o el fondo por la línea de saque lejana). `cercana_fuera` y `cinta_fuera`: la línea de saque
    cercana y la red acaban en las paredes, así que más allá no tiene que haber línea (si la hay, el ancho de la
    pista está mal)."""
    out = {}
    lines = [(*f, 160) for f in FEATURES] + [("fin_dentro", (5, 14.5, 0), (5, 16.8, 0), "v", 40),
                                             ("fin_fuera", (5, 17.3, 0), (5, 18.8, 0), "v", 40)]
    for name, a, b, key, n in lines:
        _, v, _, _, _, ok = _profiles(R, P, a, b, key, rad, n)
        out[name] = float(np.minimum(v[ok].max(axis=1), 15).mean() / 15) if ok.sum() >= n / 4 else 0.0
    for name, y, z in (("cercana_fuera", 3.05, 0), ("cinta_fuera", 10, TAPE_Z)):
        side = [0.0]
        for a, b in ((-1.5, -0.4), (10.4, 11.5)):
            _, v, _, _, _, ok = _profiles(R, P, (a, y, z), (b, y, z), "h", rad, 40)
            if ok.sum() >= 10:
                side.append(float(np.minimum(v[ok].max(axis=1), 15).mean() / 15))
        out[name] = max(side)
    return out


def _score(e: dict[str, float]) -> float:
    minus = {"fin_fuera": 2.0, "cercana_fuera": 1.5, "cinta_fuera": 0.5}
    return sum(-minus[k] * v if k in minus else v for k, v in e.items())


# mínimos para fiarse (las cámaras bien puestas de los partidos de prueba quedan bastante por encima)
MIN_EVIDENCE = {"saque_cercano": 0.85, "centro": 0.85, "red_arriba": 0.82, "red_pie": 0.35, "fin_dentro": 0.8}
MAX_BEYOND, MAX_SIDES = 0.25, 0.38
# con la cámara baja la línea de saque lejana no se distingue del suelo; solo se perdona si todo lo demás, y en
# especial la línea central acabando justo ahí, se ve casi perfecto
CLEAR_EVIDENCE = {"saque_cercano": 0.9, "centro": 0.9, "red_arriba": 0.88, "fin_dentro": 0.9}
MIN_FAR_LINE = 0.15             # contraste (niveles de gris) de la línea de saque lejana: se ve muy fina


def _far_line(img: np.ndarray, P: np.ndarray) -> float:
    """Contraste medio de la línea de saque lejana. Mide ~1 px y casi se confunde con el suelo, así que no se
    mira píxel a píxel sino la media a lo largo de toda la línea, que sí destaca sobre lo de al lado."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    o, v, _, _, _, ok = _profiles({"g": g}, P, *FEATURES[2][1:3], "g", 5)
    if ok.sum() < 40:
        return 0.0
    m = np.median(v[ok], axis=0)
    best = 0.0
    for i in np.flatnonzero(np.abs(o) <= 2):
        a, b = np.flatnonzero(np.abs(o - (o[i] - 2)) < 0.1), np.flatnonzero(np.abs(o - (o[i] + 2)) < 0.1)
        if len(a) and len(b):
            best = max(best, float(m[i] - max(m[a[0]], m[b[0]])))
    return best


def check(img: np.ndarray, P: np.ndarray) -> list[str]:
    """Motivos (en español) por los que la cámara P no encaja con lo que se ve; vacío si encaja."""
    h, w = img.shape[:2]
    e = _evidence(_ridges(img), P)
    text = {"saque_cercano": "la línea de saque cercana", "centro": "la línea central", "red_arriba": "la cinta de la red",
            "red_pie": "el pie de la red", "fin_dentro": "la línea central al llegar a la T lejana"}
    why = [f"no se ve {text[k]} donde debería ({e[k]:.2f})" for k, m in MIN_EVIDENCE.items() if e[k] < m]
    if e["fin_fuera"] > MAX_BEYOND:
        why.append("la línea central sigue más allá de la línea de saque lejana")
    if e["cercana_fuera"] > MAX_SIDES:
        why.append("la línea de saque cercana sigue más allá de las paredes")
    clear = all(e[k] >= m for k, m in CLEAR_EVIDENCE.items())
    if not clear and _far_line(img, P) < MIN_FAR_LINE:
        why.append("no se ve la línea de saque lejana donde debería")
    y = project(P, [(5, v, 0) for v in (3.05, 10, 16.95, 20)])[:, 1]
    x = project(P, [(0, 10, 0), (10, 10, 0), (0, 16.95, 0), (10, 16.95, 0)])[:, 0]
    if not (y[0] > y[1] > y[2] > y[3] and y[0] - y[2] > 0.04 * h):
        why.append("la pista no queda en un orden posible")
    if not (0.2 * w < x[1] - x[0] and 0.1 * w < x[3] - x[2] < x[1] - x[0]):
        why.append("la pista no tiene un tamaño posible")
    return why


def _starts(R: dict, w: int, h: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Parejas (línea de saque cercana, línea central) que pueden ser: (T cercana, T lejana, pendiente de la
    cercana), de más a menos clara. La T lejana es donde deja de verse la línea central."""
    # Hough elige al azar por dónde empieza y a veces se salta una línea corta: varios pases y se juntan
    V = [cv2.HoughLinesP((R["v"] > t).astype(np.uint8) * 255, 1, np.pi / d, votes, minLineLength=int(h * 0.055),
                         maxLineGap=gap) for t, d, votes, gap in ((10, 360, 35, 12), (10, 180, 25, 8), (15, 360, 25, 8),
                                                                  (7, 360, 35, 8), (12, 720, 20, 6))]
    L = [cv2.HoughLinesP((R["h"] > t).astype(np.uint8) * 255, 1, np.pi / 720, votes, minLineLength=int(w * 0.2),
                         maxLineGap=40) for t, votes in ((8, 80), (12, 60))]
    V, L = [x.reshape(-1, 4) for x in V if x is not None], [x.reshape(-1, 4) for x in L if x is not None]
    if not V or not L:
        return []
    V, L = np.concatenate(V).astype(float), np.concatenate(L).astype(float)
    tops: dict[int, np.ndarray] = {}
    out = []
    for i, s in enumerate(V):
        a, b = (s[:2], s[2:]) if s[1] < s[3] else (s[2:], s[:2])      # a: arriba (lejos), b: abajo
        if abs(b[0] - a[0]) > 0.5 * (b[1] - a[1]) or not 0.2 * w < a[0] < 0.8 * w:
            continue
        for l in L:
            p, q = (l[:2], l[2:]) if l[0] < l[2] else (l[2:], l[:2])
            if abs(q[1] - p[1]) > 0.12 * (q[0] - p[0]):
                continue
            M = np.c_[b - a, p - q]
            if abs(np.linalg.det(M)) < 1e-6:
                continue
            t, u = np.linalg.solve(M, p - a)
            x = a + t * (b - a)
            if not (0.15 < u < 0.85 and 0.75 < t < 1.35 and min(x[0] - p[0], q[0] - x[0]) > 0.1 * w and x[1] > 0.4 * h):
                continue
            if i not in tops:
                tops[i] = _trace_up(R["v"], a, b)
            out.append((x, tops[i], (q[1] - p[1]) / (q[0] - p[0]), np.linalg.norm(q - p) + 3 * np.linalg.norm(b - a)))
    out.sort(key=lambda r: -r[3])
    keep: list[tuple] = []
    for r in out:
        for k in keep:
            if np.linalg.norm(r[0] - k[0]) < 5 and np.linalg.norm(r[1] - k[1]) < 2.5:
                break
        else:
            keep.append(r)
    return [k[:3] for k in keep[:12]]


def _trace_up(v: np.ndarray, a: np.ndarray, b: np.ndarray, gap: int = 8) -> np.ndarray:
    """Extremo de arriba de la línea b→a siguiendo la cresta más allá de donde la cortó Hough (la cinta de la
    red la tapa unos píxeles: se toleran huecos de `gap`)."""
    u = (b - a) / np.linalg.norm(b - a)
    s = np.arange(-30, 3, 0.5)
    pts = a + s[:, None] * u
    o = np.arange(-2, 3)
    g = (pts[:, None] + np.stack([o, np.zeros(5)], axis=1)[None]).astype(np.float32)
    on = cv2.remap(v, g[..., 0], g[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                   borderValue=0).max(axis=1) > 8
    top = k = len(s) - 1
    while k >= 0 and top - k <= 2 * gap:
        # tras un hueco tiene que volver a verse seguida (3 px) para que cuente
        if on[k] and (top - k <= 2 or on[max(0, k - 5):k + 1].all()):
            top = k
        k -= 1
    return pts[top]


def _snap(R: dict, p: np.ndarray, size: tuple[int, int], t_near: np.ndarray, t_far: np.ndarray) -> np.ndarray | None:
    """Ajuste fino: cada línea se parte en trozos, se mide a cuántos píxeles está la cresta de verdad y se
    vuelve a resolver la cámara, con ventanas cada vez más pequeñas. La T lejana manda (se ve muy bien)."""
    from scipy.optimize import least_squares

    lb, ub = CAM_LO * np.r_[size[0], np.ones(6)], CAM_HI * np.r_[size[0], np.ones(6)]
    radii = (12, 8, 6, 4, 4, 3, 3, 3)
    ends = np.array([T_NEAR, T_FAR], float)
    for it, rad in enumerate(radii):
        P = _pose(p, size)
        world, img, normal = [], [], []
        for name, a, b, key in FEATURES:
            far = name == "saque_lejano"
            if far and it < len(radii) - 3:         # al lado de la cinta: solo cuando ya está todo en su sitio
                continue
            o, v, X, q, nr, ok = _profiles(R, P, a, b, key, 2 if far else rad)
            for i in np.array_split(np.arange(len(q)), 10):
                i = i[ok[i]]
                if len(i) < 6:
                    continue
                m = v[i].mean(axis=0)
                j = int((m - 0.02 * np.abs(o)).argmax())
                if m[j] < (1.2 if far else 3):
                    continue
                c = i[len(i) // 2]
                world.append(X[c]), img.append(q[c] + o[j] * nr[c]), normal.append(nr[c])
        if len(world) < 10:
            return None
        XX, Y, N, n = np.r_[world, ends], np.r_[img, [t_near, t_far]], np.array(normal), len(world)

        def res(p, w=1.0):
            d = _project_front(_pose(p, size), XX) - Y
            return np.r_[w * (d[:n] * N).sum(axis=1), d[n:].ravel() * [0.3, 0.05, 5, 5]]

        def jac(p, w=1.0):                          # por diferencias, con las 7 cámaras de una vez (3 veces más rápido)
            s = 1e-7 * np.maximum(1, np.abs(p)) * np.where(p > (lb + ub) / 2, -1, 1)
            u = np.stack([_pose(q, size) for q in [p, *(p + np.diag(s))]]) @ np.c_[XX, np.ones(len(XX))].T
            q = u[:, :2] / np.where(u[:, 2:] > 1e-3, u[:, 2:], 1e-3)           # (8, 2, puntos)
            d = ((q[1:] - q[0]) / s[:, None, None]).transpose(2, 1, 0)         # (puntos, 2, 7)
            return np.r_[np.reshape(w, (-1, 1)) * (d[:n] * N[:, :, None]).sum(axis=1),
                         d[n:].reshape(-1, len(p)) * np.array([[0.3], [0.05], [5], [5]])]
        for _ in range(3):                          # pesos robustos: lo que se va más de 1 px cuenta menos
            w = 1 / np.sqrt(1 + res(p)[:n] ** 2)
            p = least_squares(res, p.clip(lb + 1e-6, ub - 1e-6), bounds=(lb, ub), args=(w,), jac=jac, x_scale=CAM_SCALE,
                              max_nfev=40).x
    return p


def fit_camera(img: np.ndarray) -> np.ndarray | None:
    """Cámara P (3x4) que mejor encaja con las líneas de la pista que se ven en `img`, o None si ninguna
    pasa la comprobación (`check`)."""
    from scipy.optimize import least_squares

    h, w = img.shape[:2]
    size, R = (w, h), _ridges(img)
    lb, ub = CAM_LO * np.r_[w, np.ones(6)], CAM_HI * np.r_[w, np.ones(6)]
    near = np.array([T_NEAR, T_FAR, (4, 3.05, 0), (6, 3.05, 0)], float)
    found, ready = [], []
    for t_near, t_far, slope in _starts(R, w, h):
        cand = []
        for f in np.array([0.35, 0.45, 0.6, 0.8, 1.05]) * w:     # con dos puntos y una pendiente aún sobran cámaras
            for z in (2.0, 2.8, 3.6, 4.6):
                def res(p):
                    q = _project_front(_pose(p, size), near)
                    d = q[3] - q[2]
                    return np.r_[q[0] - t_near, q[1] - t_far, (d[1] / max(d[0], 1e-3) - slope) * 200,
                                 (p[0] - f) / 20, (p[3] - z) * 20, p[6] * 100]
                s = least_squares(res, np.array([f, 5, -2.5, z, 0, 0.25, 0]), bounds=(lb, ub), x_scale=CAM_SCALE,
                                  max_nfev=60)
                if s.cost < 60:
                    cand.append((_score(_evidence(R, _pose(s.x, size), 6)), s.x))
        cand.sort(key=lambda c: -c[0])
        best: list[tuple[float, np.ndarray]] = []         # las mejores que den a la pista anchos distintos
        for _, p in cand:
            net = _project_front(_pose(p, size), np.array([(0, 10, 0), (10, 10, 0)], float))
            wid = float(net[1, 0] - net[0, 0])
            if all(abs(wid / b[0] - 1) > 0.06 for b in best):
                best.append((wid, p))
        if best:
            ready.append((cand[0][0], best[:7], t_near, t_far))
    for _, best, t_near, t_far in sorted(ready, key=lambda r: -r[0])[:6]:
        for _, p in best:
            p = _snap(R, p, size, t_near, t_far)
            if p is not None:
                P = _pose(p, size)
                found.append((_score(_evidence(R, P)), P))
    if not found:
        return None
    P = max(found, key=lambda c: c[0])[1]        # solo la mejor: si esa no vale, una peor menos
    return None if check(img, P) else P / np.linalg.norm(P[2, :3])


# curvaturas que se prueban si la imagen no encaja recta (gran angular)
LENSES = (-0.15, -0.25, -0.35, -0.5, -0.65)


def bend(q, lens: float, size: tuple[int, int]) -> np.ndarray:
    """De la imagen enderezada a la de verdad, curvada por la lente: r_recta = r / (1 + lens·r²), con r en medias
    anchuras desde el centro."""
    c = np.array(size) / 2
    u = (np.asarray(q, float) - c) / c[0]
    r2 = (u ** 2).sum(axis=-1, keepdims=True)
    return c + u * 2 / (1 + np.sqrt(np.maximum(1 - 4 * lens * r2, 0))) * c[0]


def straighten(img: np.ndarray, lens: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = bend(np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1), lens, (w, h)).astype(np.float32)
    return cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def fit_lens(img: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Cámara y curvatura de la lente. Primero sin curvar; si no encaja, enderezando la imagen: con un gran angular
    las líneas salen curvas y ninguna cámara normal cae encima. Con la curvatura mal puesta tampoco pasa `check`."""
    P = fit_camera(img)
    if P is not None:
        return P, 0.0
    tried: dict[float, tuple[float, np.ndarray]] = {}

    def attempt(lens: float) -> None:
        flat = straighten(img, lens)
        if (P := fit_camera(flat)) is not None:
            e = _evidence(_ridges(flat), P)
            tried[lens] = _score(e) + 2 * e["saque_cercano"], P        # la línea que más se curva es la que manda
    for lens in LENSES:
        attempt(lens)
    if not tried:
        return None
    best = max(tried, key=lambda k: tried[k][0])
    for lens in (best - 0.05, best + 0.05):         # afinar alrededor de la mejor
        attempt(round(lens, 3))
    best = max(tried, key=lambda k: tried[k][0])
    return tried[best][1], best


def camera_from_H(Hm, size=(W, H)) -> np.ndarray | None:
    """Cámara completa P (3x4) a partir de la del suelo, suponiendo píxeles cuadrados y el centro óptico en el
    centro de la imagen (lo normal): de ahí se saca la focal y la orientación. Sirve para dibujar red y
    paredes sin marcar nada en alto; si no cuadran, se corrigen con los puntos en alto."""
    G = np.linalg.inv(np.asarray(Hm, float))           # metros (x, y, 1) → imagen
    cx, cy = size[0] / 2, size[1] / 2
    u = G[0] - cx * G[2]
    v = G[1] - cy * G[2]
    w = G[2]
    est = []
    den = w[0] * w[1]
    if abs(den) > 1e-12:
        est.append(-(u[0] * u[1] + v[0] * v[1]) / den)
    den = w[0] ** 2 - w[1] ** 2
    if abs(den) > 1e-12:
        est.append(-(u[0] ** 2 + v[0] ** 2 - u[1] ** 2 - v[1] ** 2) / den)
    est = [e for e in est if e > 0]
    if not est:
        return None
    f = float(np.sqrt(np.median(est)))
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    A = np.linalg.inv(K) @ G
    lam = (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1])) / 2
    r1, r2, t = A[:, 0] / lam, A[:, 1] / lam, A[:, 2] / lam
    if t[2] < 0:                                         # la pista tiene que quedar delante de la cámara
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)
    P = K @ np.c_[r1, r2, r3, t]
    # z hacia arriba: la parte de arriba de la red se ve más arriba en la imagen que su pie
    if project(P, [(5, 10, 0.88)])[0, 1] > project(P, [(5, 10, 0)])[0, 1]:
        P = K @ np.c_[r1, r2, -r3, t]
    return P / np.linalg.norm(P[2, :3])


def auto_calibrate(md: MatchDir) -> dict | None:
    """Calibra la pista sola a partir del fondo del vídeo. Devuelve lo guardado en court.json, o None (sin
    guardar nada) si no hay una cámara que encaje con todas las líneas: entonces la tiene que marcar el usuario."""
    img = background(md)
    fit = fit_lens(img)
    if fit is None:
        return None
    return save(md, points_from_H(np.linalg.inv(fit[0][:, [0, 1, 3]]), fit[0], (img.shape[1], img.shape[0]), fit[1]),
                note="automática (ajustada a las líneas de la pista); revísala en la web")


def points_from_H(Hm, P=None, size=(W, H), lens: float = 0.0) -> dict[str, list[float]]:
    """Posición en la imagen de los puntos de referencia que caen dentro (o cerca) del encuadre: los del
    suelo con la homografía y, si hay cámara completa P, también los de la red y los cristales. `lens`: Hm y P son
    de la imagen enderezada con esa curvatura (`fit_lens`), y se devuelven en la de verdad."""
    Hi = np.linalg.inv(np.asarray(Hm))
    w, h = size
    out = {}
    for name, xy in COURT_POINTS.items():
        x, y = bend(cv2.perspectiveTransform(np.float32([[xy]]), Hi)[0, 0], lens, size)
        if -40 <= x <= w + 40 and -40 <= y <= h + 40:
            out[name] = [round(float(x), 1), round(float(y), 1)]
    if P is not None:
        for name, xyz in HEIGHT_POINTS.items():
            x, y = bend(project(P, [xyz])[0], lens, size)
            if 0 <= x <= w and 0 <= y <= h:
                out[name] = [round(float(x), 1), round(float(y), 1)]
    return out


def _homography(img: np.ndarray, world: np.ndarray) -> np.ndarray:
    """Homografía imagen → metros, con un error claro si los puntos no la determinan (casi todos en la misma
    recta, dos en el mismo sitio…) o si la que sale da la pista del revés o doblada."""
    msg = "con esos puntos no se puede saber dónde está la pista: {}"
    for pts, what in ((world, "marca puntos repartidos por la pista, no todos en la misma línea"),
                      (img, "hay varios puntos en el mismo sitio o casi en línea recta")):
        # tiene que haber 4 puntos sin 3 en línea: quitando cualquiera de ellos, el resto no cae en una recta
        for k in range(len(pts)):
            rest = np.delete(pts, k, axis=0).astype(float)
            s = np.linalg.svd(rest - rest.mean(axis=0), compute_uv=False)
            if s[1] < 0.02 * s[0]:
                raise ValueError(msg.format(what))
    Hm, _ = cv2.findHomography(img, world, 0)
    if Hm is None or not np.isfinite(Hm).all() or abs(np.linalg.det(Hm / np.abs(Hm).max())) < 1e-12:
        raise ValueError(msg.format("revisa que cada uno esté en su sitio"))
    w = np.c_[img, np.ones(len(img))] @ Hm[2]          # todos los puntos marcados, al mismo lado del horizonte
    flip = np.linalg.det(Hm) / np.sign(w[0]) ** 3       # la pista vista desde arriba no puede salir en espejo
    if (np.sign(w) != np.sign(w[0])).any() or flip > 0:
        raise ValueError(msg.format("alguno está cambiado con otro (izquierda por derecha o cerca por lejos)"))
    return Hm


def save(md: MatchDir, points: dict[str, list[float]], note: str = "manual") -> dict:
    """Homografía a partir de los puntos de la imagen; guarda court.json y court_check.jpg, y recoloca a los
    jugadores ya detectados (sus pies están guardados en píxeles, así que no hace falta volver a detectarlos)."""
    names = [n for n in points if n in COURT_POINTS]
    high = [n for n in points if n in HEIGHT_POINTS]
    if len(names) < 4:
        raise ValueError("hacen falta al menos 4 puntos del suelo")
    img = np.float32([points[n] for n in names])
    world = np.float32([COURT_POINTS[n] for n in names])
    if not np.isfinite(img).all():
        raise ValueError("hay puntos sin posición")
    Hm = _homography(img, world)
    err = np.linalg.norm(cv2.perspectiveTransform(img[None], Hm)[0] - world, axis=1)
    court = {"points": {n: points[n] for n in names + high}, "H_img_to_court": Hm.tolist(),
             "reproj_error_m": dict(zip(names, err.round(3).tolist())), "auto": note}
    P = None
    if len(high) >= 2 and len(names) + len(high) >= 6:
        allp = names + high
        w3 = np.float64([(*COURT_POINTS[n], 0.0) for n in names] + [HEIGHT_POINTS[n] for n in high])
        ip = np.float64([points[n] for n in allp])
        P = camera(ip, w3)
        court["P"] = P.tolist()
        court["reproj_error_px"] = dict(zip(allp, np.linalg.norm(project(P, w3) - ip, axis=1).round(1).tolist()))
    else:                                    # sin puntos en alto: cámara deducida del suelo (aproximada)
        P = camera_from_H(Hm, proxy_size_of(md))
        if P is not None:
            court["P"], court["P_auto"] = P.tolist(), True
    check_img = draw(background(md), Hm, P=P)
    write_atomic(md / "court.json", json.dumps(court, indent=1))
    _imwrite(md / "court_check.jpg", check_img)
    remap_players(md)
    return court


def remap_players(md: MatchDir) -> None:
    p = md / "players.parquet"
    if not p.exists() or not (md / "court.json").exists():
        return
    Hm = np.array(json.loads((md / "court.json").read_text())["H_img_to_court"])
    try:
        df = read_players(p)
    except ValueError:             # dañado: hay que volver a detectarlos igualmente; la pista queda guardada
        return
    if not len(df):
        return
    c = cv2.perspectiveTransform(df[["fx", "fy"]].to_numpy(np.float32)[None], Hm)[0]
    df["cx"], df["cy"] = c[:, 0], c[:, 1]
    write_parquet(df, p)
