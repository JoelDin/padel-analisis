"""Calibración de la pista: homografía imagen (proxy: 1280x720 en 16:9, 1280x960 en 4:3) → metros.

Pista en metros: x de 0 a 10 (izquierda→derecha vista desde la cámara), y de 0 (fondo cercano a la cámara)
a 20 (fondo lejano), red en y=10, líneas de saque a 6,95 m de la red.

La calibración automática alinea las líneas blancas del suelo con las de un partido ya calibrado (ECC
sobre máscaras de líneas). Puede fallar, sobre todo en la mitad lejana: se revisa y se corrige
arrastrando los puntos en la web del partido.
"""

import json
import subprocess

import cv2
import numpy as np
import pandas as pd

from padel.config import MatchDir
from padel.video import proxy_size, proxy_size_of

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


def background(md: MatchDir, n: int = 25) -> np.ndarray:
    """Mediana de fotogramas repartidos por el vídeo: la pista sin jugadores → data/<id>/background.jpg"""
    p = md / "background.jpg"
    if p.exists():
        return cv2.imread(str(p))
    meta = json.loads((md / "meta.json").read_text())
    dur, (w, h) = meta["duration"], proxy_size(meta)
    frames = []
    for t in np.linspace(min(120, dur * 0.1), dur - min(120, dur * 0.1), n):
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.1f}", "-i", str(md / "proxy.mp4"),
                              "-frames:v", "1", "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                             capture_output=True).stdout
        if len(raw) == w * h * 3:
            frames.append(np.frombuffer(raw, np.uint8).reshape(h, w, 3))
    bg = np.median(np.stack(frames), axis=0).astype(np.uint8)
    cv2.imwrite(str(p), bg)
    return bg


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


def _line_mask(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    return ((th > 15) & (hsv[..., 1] < 120)).astype(np.float32)


def _floor(img: np.ndarray, Hm: np.ndarray) -> np.ndarray:
    poly = cv2.perspectiveTransform(np.float32([[-1, -2], [11, -2], [11, 21], [-1, 21]])[None], np.linalg.inv(Hm))[0]
    m = np.zeros(img.shape[:2], np.float32)
    cv2.fillPoly(m, [poly.astype(np.int32)], 1)
    return m


# las líneas pintadas del suelo (sin la de fondo cercano, que suele quedar fuera, ni los laterales, que
# no están pintados: son el pie de las paredes)
PAINTED = [((0, 3.05), (10, 3.05)), ((0, 16.95), (10, 16.95)), ((5, 3.05), (5, 16.95))]


def refine(img: np.ndarray, Hm: np.ndarray, iters: int = 6) -> np.ndarray:
    """Ajuste fino de la homografía «enganchando» las líneas pintadas a las líneas blancas de la imagen:
    para muchos puntos de cada línea se busca, en perpendicular, el píxel de línea más cercano y se vuelve
    a calcular la homografía con esas parejas (con RANSAC, por si alguno cae en otra línea)."""
    mask = cv2.GaussianBlur(_line_mask(img), (0, 0), 1.2)
    h, w = mask.shape
    Hm = np.asarray(Hm, float)
    for it in range(iters):
        radius = max(3, 14 - 2 * it)
        Hi = np.linalg.inv(Hm)
        src, dst = [], []
        for a, b in PAINTED:
            court = np.float32([[a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t] for t in np.linspace(0.04, 0.96, 60)])
            img_pts = cv2.perspectiveTransform(court[None], Hi)[0]
            d = img_pts[-1] - img_pts[0]
            nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
            for c, p in zip(court, img_pts):
                cand = p[None] + np.arange(-radius, radius + 1)[:, None] * nrm[None]
                ok = (cand[:, 0] >= 0) & (cand[:, 0] < w - 1) & (cand[:, 1] >= 0) & (cand[:, 1] < h - 1)
                if ok.sum() < radius:
                    continue
                cand = cand[ok]
                v = mask[cand[:, 1].round().astype(int), cand[:, 0].round().astype(int)]
                if v.max() < 0.25:
                    continue
                src.append(cand[int(v.argmax())])
                dst.append(c)
        # puntos de las líneas que se encuentran + los de la estimación actual en el resto de la pista,
        # con poco peso, para que las líneas no pintadas (fondo lejano, laterales) no se vayan
        if len(src) < 30:
            break
        H2, inl = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 0.08)
        if H2 is None:
            break
        Hm = H2
    return Hm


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
    """Prueba a alinear con cada partido ya calibrado y se queda con la alineación que mejor encaja."""
    new = background(md)
    mn = _line_mask(new)
    best = None
    for ref in MatchDir.all():
        if ref.id == md.id or not (ref / "court.json").exists() or not (ref / "background.jpg").exists():
            continue
        Href = np.array(json.loads((ref / "court.json").read_text())["H_img_to_court"])
        refimg = cv2.imread(str(ref / "background.jpg"))
        if refimg.shape != new.shape:            # otra proporción (16:9 / 4:3): no se pueden alinear
            continue
        mr = _line_mask(refimg) * _floor(refimg, Href)
        Wm = np.eye(3, dtype=np.float32)
        try:
            for s in (12, 6, 3, 1.5):
                cc, Wm = cv2.findTransformECC(cv2.GaussianBlur(mr, (0, 0), s), cv2.GaussianBlur(mn, (0, 0), s), Wm,
                                              cv2.MOTION_HOMOGRAPHY,
                                              (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), None, 5)
        except cv2.error:
            continue
        Hn = Href @ np.linalg.inv(Wm)
        Hn /= Hn[2, 2]
        Hn = refine(new, Hn)
        if best is None or cc > best[0]:
            best = (cc, Hn, ref.id)
    if best is None:
        return None
    size = new.shape[1], new.shape[0]
    return save(md, points_from_H(best[1], camera_from_H(best[1], size), size),
                note=f"automática (alineada con {best[2]} y ajustada a las líneas); revísala en la web")


def points_from_H(Hm, P=None, size=(W, H)) -> dict[str, list[float]]:
    """Posición en la imagen de los puntos de referencia que caen dentro (o cerca) del encuadre: los del
    suelo con la homografía y, si hay cámara completa P, también los de la red y los cristales."""
    Hi = np.linalg.inv(np.asarray(Hm))
    w, h = size
    out = {}
    for name, xy in COURT_POINTS.items():
        x, y = cv2.perspectiveTransform(np.float32([[xy]]), Hi)[0, 0]
        if -40 <= x <= w + 40 and -40 <= y <= h + 40:
            out[name] = [round(float(x), 1), round(float(y), 1)]
    if P is not None:
        for name, xyz in HEIGHT_POINTS.items():
            x, y = project(P, [xyz])[0]
            if 0 <= x <= w and 0 <= y <= h:
                out[name] = [round(float(x), 1), round(float(y), 1)]
    return out


def save(md: MatchDir, points: dict[str, list[float]], note: str = "manual") -> dict:
    """Homografía a partir de los puntos de la imagen; guarda court.json y court_check.jpg, y recoloca a los
    jugadores ya detectados (sus pies están guardados en píxeles, así que no hace falta volver a detectarlos)."""
    names = [n for n in points if n in COURT_POINTS]
    high = [n for n in points if n in HEIGHT_POINTS]
    if len(names) < 4:
        raise ValueError("hacen falta al menos 4 puntos")
    img = np.float32([points[n] for n in names])
    world = np.float32([COURT_POINTS[n] for n in names])
    Hm, _ = cv2.findHomography(img, world, 0)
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
    tmp = (md / "court.json").with_suffix(".tmp")
    tmp.write_text(json.dumps(court, indent=1))
    tmp.replace(md / "court.json")
    cv2.imwrite(str(md / "court_check.jpg"), draw(background(md), Hm, P=P))
    remap_players(md)
    return court


def remap_players(md: MatchDir) -> None:
    p = md / "players.parquet"
    if not p.exists() or not (md / "court.json").exists():
        return
    Hm = np.array(json.loads((md / "court.json").read_text())["H_img_to_court"])
    df = pd.read_parquet(p)
    c = cv2.perspectiveTransform(df[["fx", "fy"]].to_numpy(np.float32)[None], Hm)[0]
    df["cx"], df["cy"] = c[:, 0], c[:, 1]
    df.to_parquet(p)
