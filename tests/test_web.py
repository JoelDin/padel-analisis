"""La web y la cola de análisis, con partidos pequeños de mentira (ffmpeg los genera en un par de segundos)."""

import json
import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

from padel import config, library, pipeline
from padel.config import Match, MatchDir


@pytest.fixture
def data(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    from padel import share

    for mod in (config, library, pipeline, share):
        monkeypatch.setattr(mod, "DATA_DIR", d)
    monkeypatch.setattr(library, "TRASH", d / ".papelera")
    monkeypatch.setattr(library, "SETTINGS", d / ".ajustes.json")
    monkeypatch.setattr(library, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(library, "BACKUP_DIR", tmp_path / "copias")
    return d


@pytest.fixture
def web(data):
    from padel.labeling.app import app

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("videos")
    out = []
    for i, dur in enumerate((3, 2)):
        p = d / f"DJI_20260817_{i}'s.MP4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=s=320x180:r=25:d={dur}", "-f", "lavfi",
                        "-i", f"sine=d={dur}", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(p)], check=True)
        out.append(p)
    mute = d / "mudo.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=1", "-c:v", "libx264", str(mute)], check=True)
    return {"parts": out, "mute": mute}


def make(mid="p1", **kw) -> MatchDir:
    md = MatchDir(mid)
    md.save_match(Match(video="/no/existe/DJI_20260817113645_0061_D.MP4", **kw))
    return md


def wait(cond, s=20):
    t = time.monotonic() + s
    while not cond():
        assert time.monotonic() < t, "no acaba"
        time.sleep(0.05)


# ── biblioteca ──────────────────────────────────────────────────────
def test_vacia(web, data):
    assert web.get("/api/matches").json() == []
    assert web.get("/").status_code == 200


def test_ficha_con_video_movido(web, data):
    make()
    c = web.get("/api/matches").json()[0]
    assert c["title"] == "Partido del 17/8/2026" and c["date"] == "2026-08-17"
    assert not c["videos_ok"] and c["next"]["text"] == "Buscar los vídeos"


def test_partido_roto_no_tapa_a_los_demas(web, data):
    make("bueno")
    (data / "roto").mkdir()
    (data / "roto" / "match.json").write_text("{mal")
    assert {c["id"] for c in web.get("/api/matches").json()} == {"bueno", "roto"}


def test_crear_y_repetir(web, data, clips):
    v = [str(p) for p in reversed(clips["parts"])]
    r = web.post("/api/matches", json={"videos": v, "start": False, "teams": {"A": ["Ana", "Bea"], "B": ["Cris", "Dani"]}})
    assert r.status_code == 200, r.text
    mid = r.json()["id"]
    assert mid == "20260817_partido"
    from padel.video import parts, probe, seek_input
    m = MatchDir(mid).match
    assert [p.name for p in parts(m.video)] == [p.name for p in clips["parts"]]      # en orden, y con comilla en el nombre
    assert abs(probe(m.video)["duration"] - 5) < 0.3
    assert seek_input(m.video, 4.0, 0.5)[-1] == str(clips["parts"][1])
    again = web.post("/api/matches", json={"videos": v})
    assert again.status_code == 409 and again.json()["id"] == mid
    assert web.get("/api/browse", params={"path": str(clips["mute"].parent)}).json()["videos"][0]["used_by"] == mid


def test_crear_con_errores(web, data, clips):
    assert "sonido" in web.post("/api/matches", json={"videos": [str(clips["mute"])]}).json()["detail"]
    assert web.post("/api/matches", json={"videos": []}).status_code == 422
    r = web.post("/api/matches", json={"videos": [str(clips["parts"][0])], "teams": {"A": ["Ana", "ana"], "B": ["C", "D"]}})
    assert r.status_code == 422 and "mismo nombre" in r.json()["detail"]
    assert list(data.iterdir()) == []


def test_papelera(web, data):
    make()
    assert web.post("/m/p1/trash").status_code == 200
    assert web.get("/api/matches").json() == []
    t = web.get("/api/trash").json()[0]
    assert web.post("/api/trash/restore", json={"name": "../p1"}).status_code == 404
    assert web.post("/api/trash/restore", json={"name": t["name"]}).json() == {"id": "p1"}
    assert (data / "p1" / "match.json").exists()


def test_copia_incluye_respuestas(web, data):
    import zipfile

    md = make()
    (md / "winners.json").write_text("{}")
    (md / "identity").mkdir()
    (md / "identity" / "names.json").write_text("{}")
    f = web.post("/api/backup").json()["file"]
    assert {"p1/winners.json", "p1/identity/names.json", "p1/match.json"} <= set(zipfile.ZipFile(f).namelist())


def test_solo_local(web, data):
    make()
    assert web.post("/m/p1/trash", headers={"origin": "http://malo.com"}).status_code == 403
    assert web.get("/api/matches", headers={"host": "malo.com"}).status_code == 403
    assert web.get("/api/browse", headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert web.get("/m/.papelera/status").status_code == 404


# ── datos del partido ───────────────────────────────────────────────
def body(a=("Ana", "Bea"), **kw):
    return {"teams": {"A": list(a), "B": ["Cris", "Dani"]}, "rules": {"golden_point": False}, **kw}


def test_renombrar_arrastra_las_respuestas(web, data):
    md = make(teams={"A": ["Ana", "B2"], "B": ["Cris", "Dani"]})
    (md / "winners.json").write_text(json.dumps({"1.00": {"winner": "A", "by": "B2"}}))
    r = web.put("/m/p1/match", json=body(drive_by_set=[{"A": "B2"}]))
    assert r.json()["drive_by_set"] == [{"A": "Bea"}]
    assert json.loads((md / "winners.json").read_text())["1.00"]["by"] == "Bea"
    web.put("/m/p1/match", json=body(a=("Bea", "Ana")))          # cambiar el orden no es renombrar
    assert json.loads((md / "winners.json").read_text())["1.00"]["by"] == "Bea"


def test_tiempos_de_set(web, data):
    md = make()
    web.put("/m/p1/set_time", json={"set": 1, "edge": "start", "t": 50})
    assert md.match.start_time == 50
    assert web.put("/m/p1/set_time", json={"set": 1, "edge": "end", "t": 20}).status_code == 422
    web.put("/m/p1/set_time", json={"set": 1, "edge": "start", "t": None})
    assert md.match.start_time == 0 and md.match.set_times == []


def test_sin_datos_no_revienta(web, data):
    make()
    for e in ("status", "doubts", "timeline", "info", "labels", "score", "results", "ball/clips"):
        assert web.get(f"/m/p1/{e}").status_code == 200, e
    for e in ("winners", "identity", "stats"):
        assert web.get(f"/m/p1/{e}").status_code == 409, e
    assert web.get("/m/p1/video").status_code == 404
    assert web.get("/m/nada/status").status_code == 404


# ── vídeos movidos ──────────────────────────────────────────────────
def test_reencontrar_videos(web, data, clips, tmp_path):
    from padel.video import missing, probe, write_concat

    old = [tmp_path / "antes" / p.name for p in clips["parts"]]
    md = MatchDir("p1")
    md.root.mkdir()
    md.save_match(Match(video=str(write_concat(old, md / "videos.ffconcat"))))
    meta = probe(write_concat(clips["parts"], md / "tmp.ffconcat"))
    for p, o in zip(meta["parts"], old):
        p["file"] = str(o)
    (md / "meta.json").write_text(json.dumps(meta))
    assert len(missing(md.match.video)) == 2
    r = web.post("/m/p1/relocate", json={"folder": str(clips["mute"].parent)}).json()
    assert r == {"ok": True, "missing": []}
    assert json.loads((md / "meta.json").read_text())["parts"][0]["file"] == str(clips["parts"][0])


# ── cola ────────────────────────────────────────────────────────────
@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Sustituye los pasos de verdad por un programa que dice cómo le ha ido."""
    def install(code: str):
        f = tmp_path / "paso.py"
        f.write_text("import sys, time, os\nmid, step = sys.argv[4], sys.argv[5]\n" + code)
        monkeypatch.setattr(pipeline, "_limiter", lambda mb: [])
        real = subprocess.Popen
        monkeypatch.setattr(pipeline.subprocess, "Popen", lambda cmd, **k: real([sys.executable, str(f), *cmd[1:]], **k)
                            if "paso" in cmd else real(cmd, **k))
    return install


def test_cola_progreso_y_cancelar(web, data, fake):
    fake("print('@@log 10%', flush=True); time.sleep(.3); print('@@log 40%', flush=True); time.sleep(60)")
    make("p1"), make("p2")
    assert web.post("/m/p1/run", json={}).status_code == 200
    assert web.post("/m/p1/run", json={}).status_code == 409
    web.post("/m/p2/run", json={"steps": ["puntos"], "redo": True})
    st = lambda m: web.get(f"/m/{m}/status").json()
    wait(lambda: st("p1")["steps"]["ingest"]["pct"] == 40)
    s = st("p1")
    assert s["running"] and s["steps"]["ingest"]["eta"] is not None and s["steps"]["pista"]["state"] == "en cola"
    assert st("p2")["queued"] and st("p2")["busy_with"] == "p1"
    assert web.post("/m/p1/trash").status_code == 409
    web.post("/m/p2/cancel")
    web.post("/m/p1/cancel")
    wait(lambda: pipeline.busy_with() is None)
    assert st("p1")["steps"]["ingest"]["state"] == "cancelado" and st("p1")["steps"]["pista"]["state"] == "pendiente"
    assert not st("p2")["queued"]


def test_error_y_aviso(web, data, fake):
    fake("""
if step == 'ingest': print('Traceback raro'); print('@@error el disco no está', flush=True); sys.exit(1)
if step == 'pista': print('@@usuario márcala', flush=True); sys.exit(3)
os.kill(os.getpid(), 9)""")
    make()
    st = lambda: web.get("/m/p1/status").json()
    for step, state, msg in (("ingest", "error", "el disco no está"), ("pista", "pendiente", "márcala"),
                             ("puntos", "error", "se ha quedado sin memoria: cierra otros programas y reinténtalo")):
        web.post("/m/p1/run", json={"steps": [step]})
        wait(lambda: pipeline._job_of("p1")[0] is None)
        assert (st()["steps"][step]["state"], st()["steps"][step]["msg"]) == (state, msg)


def test_paso_interrumpido(web, data):
    md = make()
    (md / "status.json").write_text(json.dumps({"steps": {"jugadores": {"state": "en curso", "msg": "3%"},
                                                          "video": {"state": "hecho", "msg": "viejo"}}}))
    s = web.get("/m/p1/status").json()["steps"]
    assert s["jugadores"]["state"] == "interrumpido" and s["video"]["state"] == "pendiente"


def test_ingesta_real(web, data, clips):
    mid = web.post("/api/matches", json={"videos": [str(p) for p in clips["parts"]], "start": False}).json()["id"]
    pipeline.start(MatchDir(mid), ["ingest"])
    wait(lambda: pipeline._job_of(mid)[0] is None, 60)
    s = web.get(f"/m/{mid}/status").json()
    assert s["steps"]["ingest"]["state"] == "hecho", s["steps"]["ingest"]
    assert web.get(f"/m/{mid}/video", headers={"range": "bytes=0-99"}).status_code == 206
    assert not list(MatchDir(mid).root.glob("*tmp*"))


def test_respuestas(web, data):
    md = make()
    (md / "points.json").write_text(json.dumps({"points": [{"start": 10.0, "end": 20.0, "p_serve": 1.0}]}))
    assert web.put("/m/p1/winner/10.00", json={"winner": "A", "end": 20}).status_code == 200
    assert web.get("/api/matches/p1").json()["answered"] == 1
    assert web.put("/m/p1/winner/10.00", content="null").status_code == 200
    assert web.get("/api/matches/p1").json()["answered"] == 0
    assert web.put("/m/p1/review/..x", json={"verdict": "ok"}).status_code == 422
    web.put("/m/p1/review/10.00", json={"verdict": "no"})
    assert web.get("/api/matches/p1").json()["points"] == 0
    assert web.post("/m/p1/review/add", json={"t": 40}).json()["key"] == "+40.00"


def test_sin_memoria_no_arranca(web, data, fake, monkeypatch):
    fake("print('@@ok', flush=True)")
    make()
    monkeypatch.setattr(pipeline, "free_memory_mb", lambda: 3000)
    web.post("/m/p1/run", json={"steps": ["puntos"]})
    wait(lambda: pipeline._job_of("p1")[0] is None)
    s = web.get("/m/p1/status").json()["steps"]["puntos"]
    assert s["state"] == "error" and "memoria libre" in s["msg"]
    monkeypatch.setattr(pipeline, "free_memory_mb", lambda: 6000)
    assert pipeline._memory_limit() == 4500
    monkeypatch.setattr(pipeline, "free_memory_mb", lambda: 30000)
    assert pipeline._memory_limit() == 7000


def test_paginas_web_con_prefijo(web, data, monkeypatch):
    """En la versión web las páginas tienen que saber de qué prefijo cuelgan: sin él no cargan nada."""
    from padel.labeling import app as A

    assert "data-root" not in web.get("/").text and web.get("/m/no-existe").status_code == 200
    monkeypatch.setenv("PADEL_ROOT", "/padel/app")
    monkeypatch.setattr(A, "WEB", True)
    for name in ("home.html", "panel.html", "label.html", "ball.html"):
        s = A._page(name)
        assert 'data-root="/padel/app"' in s and 'data-mode="web"' in s
        assert '"/static/' not in s and "'/static/" not in s, name
