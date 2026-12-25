"""Detección: pista, jugadores, golpes, puntos, ganador e identidad, con datos inventados (sin GPU ni vídeos)."""

import json
import subprocess

import cv2
import numpy as np
import pandas as pd
import pytest

from padel import config, court
from padel.config import Match, MatchDir
from padel.events import ends, model, winner
from padel.events.features import grid, grid_features, player_frames
from padel.events.labels import from_review
from padel.events.points import Certainty, decode, detect_points, glue, hit_features, missed, noisy, second_serve, trim_edges
from padel.events.serve import merge_repeated_serves
from padel.perception import audio_hits, ball, ball_track, identity, players
from padel.perception.tables import HIT_COLS, PLAYER_COLS, empty, read_hits, read_players, write_parquet

W, H = 1280, 720
CAM = np.array([0.72 * W, 5.2, -4.5, 3.8, 0.01, 0.2, 0.0])       # detrás del fondo cercano, a 3,8 m de alto


@pytest.fixture
def md(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    m = MatchDir("prueba")
    m.save_match(Match(video=str(tmp_path / "v.mp4")))
    (m / "meta.json").write_text(json.dumps({"width": 1920, "height": 1080, "fps": 50.0, "duration": 120.0}))
    return m


# ── pista ───────────────────────────────────────────────────────────
def render(cam=CAM, far=True, center=True, net=True) -> np.ndarray:
    """Pista de pádel vista por la cámara `cam`: suelo, líneas de 6 cm, red con su cinta y su sombra."""
    P = court._pose(cam, (W, H))
    img = np.full((H, W, 3), (120, 110, 100), np.uint8)

    def quad(pts, color):
        cv2.fillPoly(img, [np.round(court.project(P, pts) * 16).astype(np.int32)], color, cv2.LINE_AA, 4)
    near = max(0.0, cam[2] + 3)
    quad([(0, near, 0), (10, near, 0), (10, 20, 0), (0, 20, 0)], (90, 70, 40))
    k = 0.03
    quad([(0, 3.05 - k, 0), (10, 3.05 - k, 0), (10, 3.05 + k, 0), (0, 3.05 + k, 0)], (235, 235, 235))
    if far:
        quad([(0, 16.95 - k, 0), (10, 16.95 - k, 0), (10, 16.95 + k, 0), (0, 16.95 + k, 0)], (235, 235, 235))
    if center:
        quad([(5 - k, 3.05, 0), (5 + k, 3.05, 0), (5 + k, 16.95, 0), (5 - k, 16.95, 0)], (235, 235, 235))
    if net:
        quad([(0, 9.9, 0), (10, 9.9, 0), (10, 10.1, 0), (0, 10.1, 0)], (30, 25, 15))
        quad([(0, 10, 0.84), (10, 10, 0.84), (10, 10, 0.92), (0, 10, 0.92)], (245, 245, 245))
    noise = np.random.default_rng(0).normal(0, 1.5, img.shape)
    return (img + noise).clip(0, 255).astype(np.uint8)


CORNERS = [(0, 3.05, 0), (10, 3.05, 0), (0, 16.95, 0), (10, 16.95, 0), (0, 10, 0), (10, 10, 0)]


def test_calibra_sola_una_pista_dibujada():
    P = court.fit_camera(render())
    assert P is not None
    err = np.linalg.norm(court.project(P, CORNERS) - court.project(court._pose(CAM, (W, H)), CORNERS), axis=1)
    assert err.max() < 8


def test_no_se_inventa_la_pista():
    noise = np.random.default_rng(1).integers(0, 255, (H, W, 3), np.uint8)
    for img in (np.zeros((H, W, 3), np.uint8), noise, render(center=False)):
        assert court.fit_camera(img) is None


def curved(img, lens):
    """Lo que grabaría un gran angular con esa curvatura."""
    c, g = np.array([W / 2, H / 2]), np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1)
    u = (g - c) / c[0]
    m = (c + u / (1 + lens * (u ** 2).sum(-1, keepdims=True)) * c[0]).astype(np.float32)
    return cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def test_calibra_sola_con_gran_angular(md, monkeypatch):
    """Las líneas salen curvas y ninguna cámara normal encaja: hay que enderezar la imagen, y los puntos que se guardan
    son los de la imagen de verdad."""
    img, lens = curved(render(), -0.25), -0.25
    assert court.fit_camera(img) is None
    monkeypatch.setattr(court, "background", lambda m, n=25: img)
    monkeypatch.setattr(court, "LENSES", (-0.15, -0.3))      # probarlas todas tarda mucho
    c = court.auto_calibrate(md)
    good = court._pose(CAM, (W, H))
    for name in ("saque_cercano_izq", "saque_cercano_T", "saque_lejano_T", "red_der"):
        want = court.bend(court.project(good, [(*court.COURT_POINTS[name], 0)])[0], lens, (W, H))
        assert np.linalg.norm(np.array(c["points"][name]) - want) < 10, name
    assert max(c["reproj_error_m"].values()) < 1.0          # lo que se deja al pasar a metros sin contar la curva


def test_con_gran_angular_tampoco_se_inventa_la_pista():
    assert court.fit_lens(curved(render(center=False), -0.25)) is None


def test_una_calibracion_mala_se_rechaza():
    """El fallo real: la línea de saque lejana puesta en el pie de la red."""
    img = render()
    good = court._pose(CAM, (W, H))
    assert court.check(img, good) == []
    world = np.float32([(0, 3.05), (10, 3.05), (0, 16.95), (10, 16.95)])
    pts = np.float32(court.project(good, [(0, 3.05, 0), (10, 3.05, 0), (0, 10, 0), (10, 10, 0)]))
    bad = court.camera_from_H(cv2.getPerspectiveTransform(pts, world), (W, H))
    assert bad is None or court.check(img, bad)
    moved = CAM.copy()
    moved[4] += 0.03
    assert court.check(img, court._pose(moved, (W, H)))


def test_auto_calibrate_no_guarda_si_no_encaja(md, monkeypatch):
    monkeypatch.setattr(court, "background", lambda m, n=25: np.zeros((H, W, 3), np.uint8))
    assert court.auto_calibrate(md) is None and not (md / "court.json").exists()
    monkeypatch.setattr(court, "background", lambda m, n=25: render())
    assert court.auto_calibrate(md)["auto"].startswith("automática")
    assert (md / "court.json").exists() and (md / "court_check.jpg").exists()


def test_puntos_mal_puestos(md, monkeypatch):
    monkeypatch.setattr(court, "background", lambda m, n=25: np.zeros((H, W, 3), np.uint8))
    names = list(court.COURT_POINTS)
    pix = court.project(court._pose(CAM, (W, H)), [(*court.COURT_POINTS[n], 0) for n in names])
    good = {n: p.tolist() for n, p in zip(names, pix) if 0 <= p[0] < W and 0 <= p[1] < H}
    assert court.save(md, good)["H_img_to_court"]
    before = (md / "court.json").read_text()
    line = {n: [100.0 + 50 * i, 200.0] for i, n in enumerate(good)}
    mirror = {n: [W - p[0], p[1]] for n, p in good.items()}
    for bad in (line, {n: [5.0, 5.0] for n in good}, mirror, dict(list(good.items())[:3])):
        with pytest.raises(ValueError):
            court.save(md, bad)
    assert (md / "court.json").read_text() == before


# ── tablas ──────────────────────────────────────────────────────────
def test_tablas_vacias_dañadas_o_que_faltan(md):
    p = md / "players.parquet"
    with pytest.raises(FileNotFoundError, match="vuelve a detectar"):
        read_players(p)
    p.write_bytes(b"PAR1 a medias")
    with pytest.raises(ValueError, match="dañado"):
        read_players(p)
    pd.DataFrame().to_parquet(p)                       # así se guardaba antes cuando no se veía a nadie
    assert list(read_players(p).columns) == list(PLAYER_COLS)
    write_parquet(empty(HIT_COLS), md / "audio_hits.parquet")
    assert len(read_hits(md / "audio_hits.parquet")) == 0
    assert not list(md.root.glob("*.tmp"))


# ── jugadores ───────────────────────────────────────────────────────
class Boxes:
    def __init__(self, img):
        import torch

        h, w = img.shape[:2]
        self.xyxy = torch.tensor([[w * .4, h * .3, w * .5, h * .7]])
        self.conf = torch.tensor([.9])
        self.data = torch.zeros(1, 17, 3)

    def __len__(self):
        return 1


class Yolo:
    """Una persona en cada imagen; con `room`, la «GPU» solo admite ese lote."""
    room, asked = 99, []

    def predict(self, imgs, **kw):
        import torch

        Yolo.asked.append(len(imgs))
        if len(imgs) > Yolo.room:
            raise torch.cuda.OutOfMemoryError("lleno")
        return [type("R", (), {"boxes": Boxes(i), "keypoints": Boxes(i)})() for i in imgs]


@pytest.fixture
def match_with_video(md, monkeypatch):
    v = md.match.video
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=6", "-pix_fmt",
                    "yuv420p", "-g", "25", v], check=True)
    (md / "meta.json").write_text(json.dumps({"width": 320, "height": 180, "fps": 25.0, "duration": 6.0}))
    good = court._pose(CAM, (W, H))
    Hi = np.linalg.inv(good[:, [0, 1, 3]])
    (md / "court.json").write_text(json.dumps({"H_img_to_court": (Hi / Hi[2, 2]).tolist()}))
    monkeypatch.setattr(players, "load_yolo", lambda name: Yolo())
    monkeypatch.setattr(players, "_fp16", dict)
    Yolo.room, Yolo.asked = 99, []
    return md


def run_players(md, log=None, **meta):
    m = {**json.loads((md / "meta.json").read_text()), **meta}
    return players.detect_players(md.match.video, m, md / "court.json", md / "players.parquet",
                                  (log if log is not None else []).append)


def test_jugadores(match_with_video):
    md, log = match_with_video, []
    df = run_players(md, log)
    assert df.dtypes.astype(str).to_dict() == PLAYER_COLS and 40 <= df.t.nunique() <= 46
    assert log[0].startswith("0/45 ") and log[-1].endswith("(100%)")
    assert read_players(md / "players.parquet").equals(df) and not players.stale(md)
    # si se mueve la pista, los recortes de antes ya no valen
    c = json.loads((md / "court.json").read_text())
    c["H_img_to_court"] = (np.array(c["H_img_to_court"]) @ np.array([[1, 0, 200], [0, 1, 150], [0, 0, 1.0]])).tolist()
    (md / "court.json").write_text(json.dumps(c))
    assert players.stale(md)
    (md / "players_crops.json").write_text("[[1,")
    assert not players.stale(md)


def test_con_gran_angular_se_amplia_tambien_la_red():
    """Con la pista pequeña en la imagen, el jugador cercano que está en la red también se busca ampliado."""
    zoom = lambda k: np.linalg.inv(np.array([[60 * k, 0, 340], [0, -25 * k, 700], [0, 0, 1.0]]))
    assert len(players.crops_for(zoom(1))) == 2                       # 600 px de ancho a la altura de la red
    assert players.crops_for(zoom(.6)) == [*players.FAR_CROPS, players.NET_CROP]
    (x0, y0, x1, y1), scale, _, strip = players.far_crops(zoom(.6), 1920, 1080)[-1]
    assert strip == (4.5, 10.5) and scale == 1.5 and 0 <= x0 < x1 <= 1920 and 0 <= y0 < y1 <= 1080


def test_jugadores_con_la_gpu_llena(match_with_video):
    Yolo.room = 3
    assert len(run_players(match_with_video))
    Yolo.room = 0
    with pytest.raises(RuntimeError, match="memoria libre en la tarjeta"):
        run_players(match_with_video)


def test_un_video_cortado_no_se_da_por_bueno(match_with_video):
    md = match_with_video
    (md / "players.parquet").write_bytes(b"lo de antes")
    with pytest.raises(RuntimeError, match="se corta en el minuto"):
        run_players(md, duration=60.0)
    config.Path(md.match.video).unlink()
    with pytest.raises(RuntimeError, match="no se pudo leer el vídeo"):
        run_players(md)
    assert (md / "players.parquet").read_bytes() == b"lo de antes"


def test_calibracion_fuera_de_la_imagen(match_with_video):
    md = match_with_video
    (md / "court.json").write_text(json.dumps({"H_img_to_court": [[1, 0, -9000], [0, 1, -9000], [0, 0, 1]]}))
    with pytest.raises(ValueError, match="pestaña Pista"):
        run_players(md)


# ── golpes y puntos ─────────────────────────────────────────────────
def wav(path, seconds, hits=(), sr=48000):
    import soundfile as sf

    rng = np.random.default_rng(0)
    x = rng.normal(0, 1e-3, int(sr * seconds))
    for t in hits:
        i = int(t * sr)
        x[i:i + 400] += rng.normal(0, 0.5, 400) * np.exp(-np.arange(400) / 80)
    sf.write(path, x.astype(np.float32), sr)


def test_golpes(tmp_path):
    p = tmp_path / "a.wav"
    for s in (0.0, 0.005):
        wav(p, s)
        assert list(audio_hits.detect_hits(p).columns)[:2] == ["t", "z"]
    for sr in (48000, 44100):                       # con 44,1 kHz se iba desviando a lo largo del vídeo
        wav(p, 60, (10.0, 59.0), sr)
        t = audio_hits.detect_hits(p).query("z > 20").t.to_numpy()
        assert np.abs(t - 10.0).min() < 0.02 and np.abs(t - 59.0).min() < 0.02


def test_sin_golpes_o_sin_jugadores_no_revienta(md):
    t, hits, pl = grid(20.0), empty(HIT_COLS), empty(PLAYER_COLS)
    X = grid_features(t, hits, player_frames(pl))
    hf = hit_features(hits, pl)
    assert len(X) == len(t) and len(hf) == 0
    assert detect_points(t, np.zeros(len(t)), hf, np.zeros(0), pl) == []
    assert merge_repeated_serves([(1.0, 5.0)], pl)[0]["start"] == 1.0
    assert len(grid(0.0)) == 0
    write_parquet(hits, md / "audio_hits.parquet")
    write_parquet(pl, md / "players.parquet")
    with pytest.raises(ValueError, match="ningún golpe"):
        model.detect(md.id)
    write_parquet(pd.DataFrame({"t": [1.0, 2.0], "z": [9.0, 9.0]}), md / "audio_hits.parquet")
    with pytest.raises(ValueError, match="ningún jugador"):
        model.detect(md.id)


def fake_match(md, n=12):
    """n puntos de 6 s cada 25 s: saque desde el fondo cercano (un punto por cada lado) y golpes cada 1,2 s; luego, silencio."""
    starts = 5 + 25.0 * np.arange(n)
    ht = np.concatenate([s + 1.2 * np.arange(6) for s in starts])
    write_parquet(pd.DataFrame({"t": ht, "z": np.full(len(ht), 20.0)}), md / "audio_hits.parquet")
    rows = []
    for t in np.arange(0, starts[-1] + 12, 1 / players.ANALYSIS_FPS):
        k = max(0, np.searchsorted(starts, t + 5) - 1)
        s, x, w = t - starts[k], 3 + 4 * (k % 2), np.sin(t * 4)
        if -5 < s < 0.3:                                      # colocados para sacar: los que restan, al fondo
            where = [(x, 0.3), (10 - x, 7.5), (3, 17.0), (7, 18.5)]
        elif 0.3 <= s < 7:                                    # jugando: el que saca sube a la red
            where = [(x + w, min(0.3 + 3 * s, 7)), (10 - x + w, 7), (3 + w, 17 + w), (7 - w, 17.5)]
        else:                                                 # entre puntos: paseando
            where = [(x, 5 + w), (10 - x, 4), (4, 13 + w), (6, 14)]
        for cx, cy in where:
            rows.append((t, .9, 0, 0, 0, 30, 60, 15, 60, cx, cy, b""))
    write_parquet(pd.DataFrame(rows, columns=list(PLAYER_COLS)).astype(
        {c: k for c, k in PLAYER_COLS.items() if k != "object"}), md / "players.parquet")
    (md / "meta.json").write_text(json.dumps({"width": 1920, "height": 1080, "fps": 50.0, "duration": starts[-1] + 12}))
    return starts


def test_segundo_saque(md):
    """Dos saques desde el mismo sitio son falta y segundo saque… si van seguidos; si pasa medio minuto, no."""
    rows = [(t, .9, 0, 0, 0, 30, 60, 15, 60, x, y, b"") for t in np.arange(0, 80, .13) for x, y in ((7, .3), (3, 7), (3, 16.5))]
    pl = pd.DataFrame(rows, columns=list(PLAYER_COLS))
    got = merge_repeated_serves([(5.0, 7.0), (12.0, 20.0), (60.0, 64.0)], pl)
    assert [(p["start"], p["end"], p["repeats"]) for p in got] == [(5.0, 20.0, 1), (60.0, 64.0, 0)]


def test_un_ordenador_sin_partidos_etiquetados_usa_lo_que_trae_el_programa(md, monkeypatch, tmp_path):
    starts = fake_match(md)
    assert model.BUNDLED.exists()
    pts = model.detect(md.id)
    assert pts and all(a["end"] <= b["start"] for a, b in zip(pts, pts[1:]))
    assert sum(min(abs(p["start"] - s) for p in pts) < 1 for s in starts) >= len(starts) // 2
    monkeypatch.setattr(model, "BUNDLED", tmp_path / "no_esta.npz")
    monkeypatch.setattr(model.load_bundled, "__defaults__", (tmp_path / "no_esta.npz",))
    with pytest.raises(RuntimeError, match="ningún partido etiquetado"):
        model.detect(md.id)


def test_el_reparto_de_puntos():
    """Cada punto empieza en su saque y acaba en su último golpe, aunque entre medias no haya silencio."""
    t = grid(60.0)
    ht = np.array([5.0, 6.2, 7.4, 8.6, 11.0, 12.1, 13.3, 30.0, 40.0, 41.0, 42.0])
    serve = np.full(len(ht), 0.02)
    serve[[0, 4, 8]] = 0.95                                   # el del 11,0 viene 2,4 s después del último golpe
    prob = np.where(((t >= 5) & (t <= 9)) | ((t >= 11) & (t <= 14)) | ((t >= 40) & (t <= 43)), 0.95, 0.05)
    assert decode(t, prob, ht, serve) == [(0, 3), (4, 6), (8, 10)]
    assert decode(t, np.zeros(len(t)), ht, np.zeros(len(ht))) == []


def test_el_segundo_saque_no_es_el_bote():
    """Falta a los 10 s, bote a los 14 y segundo saque a los 16 (el que saca sube a la red): el del saque es el de los 16."""
    hf = pd.DataFrame({"t": [10.1, 14.0, 16.0, 17.2, 18.4], "z": [15., 9, 15, 15, 15], "a_S0b": [-1., 0, -1.2, np.nan, 0]})
    r = {"start": 10.0, "end": 20.0, "first_serve_fault": True}
    assert second_serve(r, hf) == 2 and second_serve({**r, "second": 17.1}, hf) == 3
    assert second_serve({**r, "end": 12.0}, hf) is None


def test_un_punto_corto_no_se_une_al_siguiente():
    pl = pd.DataFrame([{"t": t, "cx": x, "cy": y, "conf": .9} for t in np.arange(0, 40, .1) for x, y in ((6.5, .3), (3, 8), (2, 19), (8, 19))])
    assert [r["repeats"] for r in merge_repeated_serves([(5.0, 7.0), (15.0, 20.0)], pl)] == [1]          # falta: vuelve a sacar
    assert [r["repeats"] for r in merge_repeated_serves([(5.0, 10.0), (19.0, 25.0)], pl)] == [0, 0]      # han pasado 14 s


def test_un_saque_oido_dos_veces_es_un_solo_punto():
    ht = np.array([5.0, 5.5, 7.0, 9.0, 20.0, 24.0])
    serve = np.array([.1, .8, 0, 0, .9, .9])
    assert glue([(0, 0), (1, 3), (4, 4), (5, 5)], ht, serve, 3.0) == [(1, 3), (4, 4), (5, 5)]      # empieza en el más claro
    assert glue([(0, 0), (1, 3)], ht, serve[::-1], 3.0) == [(0, 3)] and glue([], ht, serve, 3.0) == []


def test_se_avisa_de_un_rato_de_juego_sin_punto():
    t = grid(80.0)
    pts = [{"start": 5.0, "end": 12.0}, {"start": 50.0, "end": 60.0}, {"start": 75.0, "end": 79.0}]
    on = lambda *s: sum(((t >= a) & (t < b)) * .9 for a, b in s)
    no = np.zeros(0)
    assert missed(t, on((5, 12), (28, 31), (50, 60)), pts, no, no) == [{"start": 26.0, "end": 33.0}]
    assert missed(t, on((15, 18), (45, 48), (28, 29), (66, 69)), pts, no, no) == []      # junto a un punto (falta, final) o muy corto
    assert missed(t, on((0, 3)), pts, no, no) == [] == missed(t, on((28, 31)), [], no, no)       # antes del primero: peloteo
    # un saque sin juego detrás: una doble falta (a 28 y 35 s) es una sola pregunta; a 42 s es el primer saque del punto de 50
    ht, serve = np.array([13.0, 20.0, 28.0, 35.0, 42.0]), np.array([.9, .1, .8, .6, .9])
    got = missed(t, on((28, 31)), pts, ht, serve)
    assert [(q["start"], q["end"], q["p_serve"]) for q in got] == [(27.85, 32.0, .8)]
    # un saque dudoso seguido de juego, junto a un punto (caso real: saque de la pareja del fondo y resto a la red)
    weak = [np.array([20.0, 21.0, 22.0]), np.array([.3, .01, .01])]
    assert [q["start"] for q in missed(t, on((20, 23)), pts, *weak)] == [19.85]
    assert missed(t, on((20, 21)) * .6, pts, *weak) == []
    # lo mismo, pero sin saber cuál de tres golpes seguidos es el saque (caso real): ninguno llega solo a la mitad
    three, brief = [np.array([19.8, 20.0, 20.4, 22.0]), np.array([.12, .16, .14, .01])], on((20, 21.5)) * .8
    assert (Certainty(t, brief, *three).starts() < .5).all()
    assert len(missed(t, brief, pts, *three)) == 1 and missed(t, brief, pts, three[0][1:], np.array([.05, .01, .01])) == []


def test_lo_seguro_que_es_un_punto():
    t, ht = grid(60.0), np.array([5.0, 6.2, 7.4, 20.0, 21.0, 22.5, 24.0, 25.0, 26.0])
    serve = np.array([.95, .02, .02, .95, .02, .02, .5, .02, .02])
    prob = np.where(((t >= 5) & (t <= 8)) | ((t >= 20) & (t <= 27)), .95, .05)
    sure = Certainty(t, prob, ht, serve)
    assert np.flatnonzero(sure.starts() > .5).tolist() == [0, 3] and sure.starts().max() <= 1
    assert sure(4.85, 8.2) > .9 and sure(40.0, 45.0) == 0
    assert sure(19.85, 26.8, near_end=1) + sure(19.85, 23.3, near_end=1) <= 1.0001 and sure(19.85, 26.8) < sure(4.85, 8.2)      # ¿uno o dos?
    assert Certainty(t, prob, np.zeros(0), np.zeros(0))(1.0, 2.0) == 0
    # rebajando la prueba de «se está jugando» manda más haber visto el saque
    dim = np.where(serve > .9, .1, serve)
    assert Certainty(t, prob, ht, dim)(4.85, 8.2) > .95 > .75 > Certainty(t, prob, ht, dim, play_t=2, serve_t=.7)(4.85, 8.2)
    assert Certainty(t, prob, ht, serve, play_t=2, serve_t=.7)(4.85, 8.2) > .95


def test_da_igual_donde_este_el_fondo():
    """La misma jugada con los metros del fondo mal calibrados da los mismos números."""
    rows = [(x, y) for x, y in ((3, 0.5), (7, 7.5), (3, 17.0), (7, 19.0))]
    def frames(k):
        r = [(i * .13, .9, 0, 0, 0, 30, 60, 15, 60, x, 10 + (y - 10) * k, b"") for i in range(60) for x, y in rows]
        return player_frames(pd.DataFrame(r, columns=list(PLAYER_COLS)))
    a, b = frames(1.0), frames(1.3)
    assert np.allclose(a[["Nf", "Nb", "Ff", "Fb"]], b[["Nf", "Nb", "Ff", "Fb"]])


def test_lo_que_se_aprende_de_las_revisiones(md):
    """Un «sí» sin tocar los tiempos no confirma dónde empieza ni dónde acaba; un «no» es que ahí no se jugaba."""
    (md / "review.json").write_text(json.dumps({
        "10.00": {"verdict": "ok", "orig_end": 30.0}, "50.00": {"verdict": "no", "orig_end": 55.0},
        "100.00": {"verdict": "ok", "start": 102.0, "splits": [120.0], "ends": [112.0], "orig_end": 140.0},
        "200.00": {"verdict": "ok", "splits": [220.0], "orig_end": 240.0},                     # falta dónde acaba el primero
        "+300.00": {"added": True, "verdict": "ok", "t0": 300.0, "t1": 310.0}, "roto": {}}))
    lab = from_review(md)
    assert [(r["start"], r["end"], r["start_ok"], r["end_ok"]) for r in lab.rallies] == [
        (10.0, 30.0, False, False), (102.0, 112.0, True, True), (120.0, 140.0, True, False)]
    assert lab.known(np.array([5.0, 11.0, 20.0, 29.0, 52.0, 103.0, 115.0, 139.5, 210.0, 305.0])).tolist() == [
        False, False, True, False, True, True, True, False, False, False]
    assert [r["start"] for r in lab.sure_starts()] == [102.0, 120.0]


def test_aprende_de_lo_que_corrige_el_usuario(md):
    starts = fake_match(md)
    d = model.load(md)
    n = len(model.training_set(d))
    (md / "review.json").write_text(json.dumps({f"{s:.2f}": {"verdict": "ok", "start": s - .15, "end": s + 7} for s in starts[:6]}))
    d = model.load(md)
    base = model.training_set(d)
    assert len(base) == n + 1 and base[-1].key == model.key(md.id, "revisiones") and base[-1].ys.sum() >= 6
    assert all(t.key != md.id for t in base)
    (md / "review.json").write_text("{a medias")
    assert model.detect(md.id)


def test_ruido_de_otra_pista():
    h = pd.DataFrame({"t": np.arange(50.0), "z": np.full(50, 20.0)})
    x = noisy(h, 1, 0.5, 0.8)
    assert 60 < len(x) < 90 and (x.orig >= 0).sum() == 50 and x.t.is_monotonic_increasing
    assert np.allclose(x[x.orig >= 0].t, h.t) and x[x.orig < 0].z.max() < 20


def test_el_final_solo_se_acorta():
    class Fake:
        def __init__(self, f):
            self.f = f

        def predict_proba(self, x):
            return np.c_[1 - self.f(x), self.f(x)]

        def predict(self, x):
            return np.full(len(x), 0.6)
    m = ends.EndModel([])
    assert not m.ok
    pts = [{"start": 0.0, "end": 9.0}, {"start": 20.0, "end": 21.5}, {"start": 40.0, "end": 41.0}]
    t = np.array([0.1, 2.0, 4.0, 8.2, 20.1, 21.4])
    X = pd.DataFrame({"z": np.ones(len(t))})
    assert m.adjust(pts, t, X) == pts                          # sin entrenar no se toca nada
    m.ok, m.inside, m.tail = True, Fake(lambda x: (x.ts.to_numpy() < 5).astype(float)), Fake(None)
    out = m.adjust(pts, t, X)
    assert [round(p["end"], 2) for p in out] == [4.6, 21.5, 41.0]
    assert [p["start"] for p in out] == [0.0, 20.0, 40.0]


def test_ningun_punto_se_queda_en_nada():
    pts = [{"start": 0.0, "end": 0.4}, {"start": 10.0, "own_start": 17.0, "end": 17.3}, {"start": 18.2, "end": 30.0}]
    assert [p["end"] for p in ends.lengthen(pts)] == [2.0, 18.2, 30.0]      # el segundo no pisa el tercero
    assert ends.lengthen([]) == []


# ── quién gana el punto ─────────────────────────────────────────────
def answered(md, n, seed=0):
    rng = np.random.default_rng(seed)
    won = rng.random(n) > 0.5
    df = pd.DataFrame({"a": won + rng.normal(0, 1, n), "b": rng.normal(size=n)}, index=[f"{i}.00" for i in range(n)])
    return df, {k: bool(v) for k, v in zip(df.index, won)}


def test_el_ganador_solo_se_entrena_si_cambian_las_respuestas(md, monkeypatch):
    import sklearn.ensemble as se

    fits, real = [], se.RandomForestClassifier.fit
    monkeypatch.setattr(se.RandomForestClassifier, "fit", lambda self, *a, **k: fits.append(1) or real(self, *a, **k))
    winner._models.clear()
    feats, won = answered(md, winner.MIN_TRAIN + 20)
    winner.save_training(md, feats, won)
    first = winner.predict(md, feats)
    n = len(fits)
    assert n and winner.predict(md, feats) == first and len(fits) == n
    mtime = (md / "winner_train.parquet").stat().st_mtime_ns
    winner.save_training(md, feats, won)
    assert (md / "winner_train.parquet").stat().st_mtime_ns == mtime
    k = feats.index[0]
    winner.save_training(md, feats, {**won, k: not won[k]})
    winner.predict(md, feats)
    assert len(fits) > n
    # la confianza de lo ya respondido es la de un modelo que no lo ha visto: no puede acertarlo todo de memoria
    assert np.mean([(first[k] > .5) == won[k] for k in won]) < 1.0


def test_ganador_con_pocos_datos_o_ficheros_dañados(md):
    feats, won = answered(md, winner.MIN_TRAIN + 5)
    assert winner.predict(md, feats) == {}
    winner.save_training(md, feats, {k: True for k in won})          # siempre gana el mismo lado
    assert winner.predict(md, feats) == {}
    (md / "winner_train.parquet").write_bytes(b"roto")
    assert winner.predict(md, feats) == {}


def test_las_pistas_se_rehacen_si_cambia_el_punto(md, monkeypatch):
    calls = []

    def feats(ctx, t, c, start, end, t_serve, serve_near):
        calls.append(end)
        return {"dur": end - t_serve, "serve_near": float(serve_near)}
    monkeypatch.setattr(winner, "_Ctx", lambda m: None)
    monkeypatch.setattr(winner, "features", feats)
    d = md / "ball" / "points"
    d.mkdir(parents=True)
    t = np.arange(9, 22, 0.02)
    for k in ("10.00", "50.00"):
        np.savez_compressed(d / f"{k}.npz", t=t, c=np.zeros((0, 4), np.float32))
    p = {"key": "10.00", "start": 10.0, "end": 19.0, "t_serve": 10.2, "serve_near": True}
    assert len(winner.feature_table(md, [p])) == 1 and calls == [19.0]
    winner.feature_table(md, [p])
    assert calls == [19.0]
    winner.feature_table(md, [{**p, "end": 15.0}])                   # el usuario ha acortado el punto
    assert calls == [19.0, 15.0]
    assert len(winner.feature_table(md, [{**p, "end": 40.0}])) == 0      # la bola no se siguió hasta ahí
    (d / "50.00.npz").write_bytes(b"PK roto")
    assert winner.load_cands(md, "50.00") is None
    (md / "winner_feats.parquet").write_bytes(b"roto")
    assert len(winner.feature_table(md, [p])) == 1


def test_bola_sin_modelo_o_sin_video(md, tmp_path):
    with pytest.raises(FileNotFoundError, match="falta el detector de bola"):
        ball.load_model(tmp_path / "ball.pt")
    (tmp_path / "ball.pt").write_bytes(b"roto")
    with pytest.raises(RuntimeError, match="dañado"):
        ball.load_model(tmp_path / "ball.pt")

    class Net(__import__("torch").nn.Linear):
        pass
    with pytest.raises(RuntimeError, match="no se pudo leer el vídeo"):
        ball_track.detect_window(md, -1.0, 2.0, Net(1, 1))


def test_bola_con_mas_resolucion(md, tmp_path, monkeypatch):
    """El archivo del modelo dice a qué ancho mira, y las posiciones salen siempre en píxeles del proxy."""
    import torch
    net = ball.BallNet(4)
    ball.save_model(net.state_dict(), tmp_path / "hd.pt", 1920, 4)
    assert ball.load_model(tmp_path / "hd.pt", torch.device("cpu")).width == 1920
    torch.save(ball.BallNet().state_dict(), tmp_path / "viejo.pt")
    assert ball.load_model(tmp_path / "viejo.pt", torch.device("cpu")).width == 1280

    class Spot(torch.nn.Module):             # «ve» la bola donde el fotograma es blanco
        width = 1920

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            assert x.shape[-2:] == (1088, 1920)
            return x[:, 3] * 20 - 10
    seen = []

    def frames(video, t0, dur, size):
        seen.append(size)
        for _ in range(3):
            f = np.zeros((size[1], size[0], 3), np.uint8)
            f[600, 900] = 255
            yield f
    monkeypatch.setattr(ball_track, "_frames", frames)
    monkeypatch.setattr(ball_track, "proxy_size_of", lambda m: (1280, 720))
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: __import__("contextlib").nullcontext())
    t, c = ball_track.detect_window(md, 5.0, 6.0, Spot())
    assert seen == [(1920, 1080)] and len(t) == 1 and c[0][0][:2] == (600.0, 400.0)


def test_bola_se_repite_si_cambia_el_detector(md, monkeypatch):
    from padel.events import winner
    p, calls, tag = {"key": "10.00", "start": 10.0, "end": 12.0}, [], ["a"]
    monkeypatch.setattr(ball, "load_model", lambda: None)
    monkeypatch.setattr(ball, "model_tag", lambda: tag[0])
    monkeypatch.setattr(ball_track, "detect_window",
                        lambda m, a, b, model: (calls.append(a), (np.arange(a, b, 0.04), [[] for _ in np.arange(a, b, 0.04)]))[1])
    monkeypatch.setattr(winner, "missing", lambda v: gone[0])
    gone, run = [False], lambda: winner.track_points(md, [p], log=lambda _: None)
    assert run() == 1 and run() == 0
    pd.DataFrame({"dur": [2.0]}, index=["10.00"]).to_parquet(md / "winner_feats.parquet")
    tag[0], gone[0] = "b", True
    assert run() == 0                        # sin el vídeo se queda lo que había
    gone[0] = False
    assert run() == 1 and run() == 0 and len(calls) == 2
    assert not len(pd.read_parquet(md / "winner_feats.parquet"))     # las pistas viejas no se mezclan


# ── identidad ───────────────────────────────────────────────────────
def test_identidad(md, monkeypatch):
    fake_match(md, 3)
    (md / "proxy.mp4").write_bytes(b"")
    monkeypatch.setattr(identity, "proxy_size_of", lambda m: (W, H))
    monkeypatch.setattr(identity, "_frame", lambda m, t, size: np.full((H, W, 3), 90, np.uint8))
    pts = [{"key": f"{s:.2f}", "start": s, "end": s + 6, "t_serve": s, "serve_near": True} for s in (5.0, 30.0)]
    df = identity.collect(md, pts)
    assert set(df.key) == {"5.00", "30.00"} and (df[df.server].y < 1).all()
    assert len(list((md / "identity" / "thumbs").iterdir())) == len(df) == len(identity.load_crops(md))
    monkeypatch.setattr(identity, "_frame", lambda m, t, size: None)
    with pytest.raises(RuntimeError, match="proxy.mp4"):
        identity.collect(md, pts)
    assert len(identity.load_crops(md)) == len(df)                   # lo de antes sigue
    assert len(identity.collect(md, [])) == 0 and identity.analyse(md, []) is None
    (md / "identity" / "crops.parquet").write_bytes(b"roto")
    (md / "identity" / "names.json").write_text("{")
    assert identity.load_crops(md) is None and identity.load_names(md) == {}
    with pytest.raises(ValueError):
        identity.save_names(md, None, {"A": ["a", "b"]})


def test_lo_que_saca_la_pareja_del_fondo_al_final_no_se_tira():
    """Los saques del fondo salen poco claros: solo sobra lo que no tiene ni rastro de saque (peloteo)."""
    pts = [{"start": float(a), "p_serve": s} for a, s in ((60, .0), (100, .9), (150, .01), (200, .7), (240, .15), (280, .03), (320, .0))]
    assert [p["start"] for p in trim_edges(pts)] == [100, 150, 200, 240, 280]
    assert trim_edges(pts[2:3]) == pts[2:3]           # sin ningún saque claro no se sabe dónde empieza: se queda todo
