"""Exportar un partido, abrirlo en otro sitio y traer de vuelta las respuestas."""

import io
import json
import zipfile

import pandas as pd

from padel.config import MatchDir
from padel.video import write_concat
from tests.test_web import data, make, web  # noqa: F401


def full(mid="p1"):
    md = make(mid, teams={"A": ["Ana", "Bea"], "B": ["Cris", "Dani"]})
    m = md.match
    m.video = str(write_concat(["/secreto/carpeta/uno's.MP4", "/secreto/carpeta/dos.MP4"], md / "videos.ffconcat"))
    md.save_match(m)
    (md / "meta.json").write_text(json.dumps({"duration": 100.0, "fps": 25, "width": 1280, "height": 720, "proxy": [1280, 720], "parts": [
        {"file": "/secreto/carpeta/uno's.MP4", "start": 0, "duration": 60}, {"file": "/secreto/carpeta/dos.MP4", "start": 60, "duration": 40}]}))
    (md / "points.json").write_text(json.dumps({"points": [{"start": 10.0, "end": 20.0, "p_serve": 1.0}, {"start": 30.0, "end": 40.0, "p_serve": 1.0}]}))
    (md / "winners.json").write_text(json.dumps({"10.00": {"winner": "A", "by": "Ana", "end": 20.0}}))
    pd.DataFrame({"t": [1.0], "cx": [5.0], "cy": [5.0], "conf": [.9], "kp": [b"x"]}).to_parquet(md / "players.parquet")
    (md / "identity" / "thumbs").mkdir(parents=True)
    (md / "identity" / "thumbs" / "3.jpg").write_bytes(b"jpg")
    return md


def test_ida_y_vuelta(web, data, tmp_path):
    md = full()
    (md / "ligero.mp4").write_bytes(b"video")
    f = web.get("/m/p1/export", params={"video": 1}).content
    inner = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(io.BytesIO(f)).read("datos.zip")))
    assert not any(b"secreto" in inner.read(n) for n in inner.namelist())        # sin rutas de este ordenador
    web.post("/m/p1/trash")
    r = web.post("/api/import", content=f).json()
    assert r == {"id": "p1", "merged": False, "answers": 1}
    new = MatchDir("p1")
    assert (new / "proxy.mp4").read_bytes() == b"video" and (new / "identity/thumbs/3.jpg").exists()
    assert "kp" not in pd.read_parquet(new / "players.parquet")
    assert web.get("/m/p1/status").json()["missing"] == ["uno's.MP4", "dos.MP4"]
    # se responde fuera, con un nombre corregido, y se trae de vuelta: lo de aquí que no se tocó sigue
    (new / "winners.json").write_text(json.dumps({"30.00": {"winner": "B", "by": "Daniel", "end": 40.0}}))
    m = new.match
    m.teams["B"] = ["Cris", "Daniel"]
    new.save_match(m)
    back = web.get("/m/p1/export").content
    (new / "winners.json").write_text(json.dumps({"10.00": {"winner": "A", "by": "Dani", "end": 20.0}}))
    m.teams["B"] = ["Cris", "Dani"]
    new.save_match(m)
    r = web.post("/api/import", content=back).json()
    assert r == {"id": "p1", "merged": True, "answers": 1}
    assert json.loads((new / "winners.json").read_text()) == {"10.00": {"winner": "A", "by": "Daniel", "end": 20.0},
                                                               "30.00": {"winner": "B", "by": "Daniel", "end": 40.0}}
    assert list((tmp_path / "copias").glob("*.zip"))
    assert not [p for p in data.iterdir() if p.name.startswith(".impor")]


def test_ficheros_malos(web, data):
    assert web.post("/api/import", content=b"hola").status_code == 422
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("partido.json", json.dumps({"app": "padel-recortes", "format": 1, "id": "../../malo"}))
        z.writestr("match.json", json.dumps({"video": "x.mp4"}))
        z.writestr("../../fuera.txt", "x")
        z.writestr("status.json", "x")
    r = web.post("/api/import", content=b.getvalue()).json()
    md = MatchDir(r["id"])
    assert md.root.parent == data and [p.name for p in md.root.iterdir()] == ["match.json"]
    assert not (data.parent / "fuera.txt").exists() and not (data.parent.parent / "fuera.txt").exists()


def test_fichero_a_medias(web, data):
    full()
    f = web.get("/m/p1/export").content
    r = web.post("/api/import", content=f[:len(f) // 2])
    assert r.status_code == 422 and "incompleto" in r.json()["detail"]


def test_lo_cambiado_aqui_despues_de_importar_no_se_deshace(web, data):
    """Fuera se responde y se trae dos veces; entre medias, lo que ya había venido se corrige aquí."""
    md = full()
    out = web.get("/m/p1/export").content
    here = md.root
    away = data / "fuera"
    here.rename(data / ".aqui")                   # el otro sitio: el mismo partido, importado
    web.post("/api/import", content=out)
    here.rename(away)
    ans = lambda **kw: {**kw, "end": 40.0}
    W = lambda d: json.loads((d / "winners.json").read_text())

    def swap(to):                                 # solo uno de los dos sitios está puesto a la vez
        a, b = (away, data / ".aqui") if to == "fuera" else (data / ".aqui", away)
        if here.exists():
            here.rename(b)
        a.rename(here)
    swap("fuera")
    web.put("/m/p1/winner/30.00", json=ans(winner="A"))
    web.post("/m/p1/title", json={"title": "De fuera"})
    one = web.get("/m/p1/export").content
    swap("aqui")
    web.post("/api/import", content=one)
    assert W(here)["30.00"]["winner"] == "A" and md.match.title == "De fuera"
    web.put("/m/p1/winner/30.00", json=ans(winner="B"))          # aquí se corrige lo que vino
    web.post("/m/p1/title", json={"title": "De aquí"})
    swap("fuera")
    web.put("/m/p1/winner/10.00", json={"winner": "B", "end": 20.0})
    two = web.get("/m/p1/export").content
    swap("aqui")
    web.post("/api/import", content=two)
    assert W(here)["30.00"]["winner"] == "B" and W(here)["10.00"]["winner"] == "B" and md.match.title == "De aquí"
    # y si fuera, ya con lo de aquí, se vuelve a poner como estaba, eso sí es un cambio de fuera
    three = web.get("/m/p1/export").content
    swap("fuera")
    web.post("/api/import", content=three)
    assert W(here)["30.00"]["winner"] == "B" and md.match.title == "De aquí"
    web.put("/m/p1/winner/30.00", json=ans(winner="A"))
    four = web.get("/m/p1/export").content
    swap("aqui")
    web.post("/api/import", content=four)
    assert W(here)["30.00"]["winner"] == "A"
