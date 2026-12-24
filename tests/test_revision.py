"""Fallos encontrados al revisar el código: cada prueba reproduce uno."""

import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from padel import library, pipeline, share
from padel.config import Match, MatchDir
from tests.test_deteccion import match_with_video, md, run_players  # noqa: F401
from tests.test_share import full
from tests.test_web import data, fake, make, wait, web  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
read = lambda p: json.loads(p.read_text())
write = lambda p, d: p.write_text(json.dumps(d))


# ── llevarse un partido y traerlo ───────────────────────────────────
@pytest.fixture
def places(data, tmp_path, monkeypatch):
    """Dos sitios con sus partidos: `go("web")` y `go("pc")` cambian de uno a otro."""
    def go(name):
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        from padel import config

        for mod in (config, library, pipeline, share):
            monkeypatch.setattr(mod, "DATA_DIR", d)
        return MatchDir("p1")
    return go


def carry(md) -> io.BytesIO:
    return io.BytesIO(share.export(md).read_bytes())


def test_traer_no_pisa_lo_corregido_aqui(places):
    """Lo que fuera no se tocó no puede deshacer lo que mientras tanto se ha cambiado en el ordenador."""
    places("pc")
    pc = full()
    f = carry(pc)
    w = places("web")
    share.import_(f)
    W = read(w / "winners.json")
    write(w / "winners.json", {**W, "30.00": {"winner": "B", "by": "Dani", "end": 40.0}})
    back = carry(w)
    pc = places("pc")
    write(pc / "winners.json", {"10.00": {"winner": "B", "by": "Cris", "end": 20.0}})
    write(pc / "review.json", {"10.00": {"verdict": "ok", "end": 19.0}})
    m = pc.match
    m.title, m.known_result, m.set_times, m.teams["A"] = "Final", [(6, 4), (6, 3)], [(5.0, 50.0)], ["Ana", "Berta"]
    pc.save_match(m)
    share.import_(back)
    assert read(pc / "winners.json") == {"10.00": {"winner": "B", "by": "Cris", "end": 20.0},
                                         "30.00": {"winner": "B", "by": "Dani", "end": 40.0}}
    assert read(pc / "review.json") == {"10.00": {"verdict": "ok", "end": 19.0}}
    got = pc.match
    assert (got.title, got.known_result, got.set_times, got.teams["A"]) == ("Final", [(6, 4), (6, 3)], [(5.0, 50.0)], ["Ana", "Berta"])


def test_traer_lo_cambiado_fuera(places):
    """Lo que sí se cambió fuera manda, y si aquí se corrigió un nombre, sus respuestas lo llevan."""
    places("pc")
    f = carry(full())
    w = places("web")
    share.import_(f)
    write(w / "winners.json", {"10.00": {"winner": "A", "by": "Bea", "end": 20.0}})
    m = w.match
    m.known_result, m.rules.golden_point = [(7, 5)], False
    w.save_match(m)
    back = carry(w)
    pc = places("pc")
    m = pc.match
    m.teams["A"] = ["Ana", "Berta"]
    pc.save_match(m)
    share.import_(back)
    assert read(pc / "winners.json")["10.00"]["by"] == "Berta"
    assert pc.match.known_result == [(7, 5)] and not pc.match.rules.golden_point and pc.match.teams["A"] == ["Ana", "Berta"]


def test_traer_sin_nombres_no_borra_los_de_aqui(places):
    """Un .padel de antes de poner los jugadores no cambia «Ana» por «A1» ni borra el resultado."""
    places("pc")
    pc = full()
    named = pc.match
    pc.save_match(Match(video=named.video))
    f = carry(pc)
    named.known_result = [(6, 1)]
    pc.save_match(named)
    share.import_(f)
    assert pc.match.teams == named.teams and pc.match.known_result == [(6, 1)]
    assert read(pc / "winners.json")["10.00"]["by"] == "Ana"


def test_traer_las_etiquetas(places):
    """La web deja etiquetar el partido a mano: eso también vuelve."""
    a, b, c = ({"start": s, "end": s + 5, "winner": "A", "by": "Ana"} for s in (10.0, 30.0, 50.0))
    places("pc")
    pc = full()
    write(pc / "labels.json", {"rallies": [a, b]})
    f = carry(pc)
    w = places("web")
    share.import_(f)
    write(w / "labels.json", {"rallies": [{**a, "start": 10.4}, b, c]})      # uno movido y uno nuevo
    back = carry(w)
    pc = places("pc")
    write(pc / "labels.json", {"rallies": [a, {**b, "winner": "B"}]})        # y aquí se corrigió otro
    share.import_(back)
    assert read(pc / "labels.json")["rallies"] == [{**a, "start": 10.4}, {**b, "winner": "B"}, c]


def test_traer_a_la_copia_que_toca(places):
    """Con dos partidos del mismo vídeo, las respuestas van al que se exportó."""
    places("pc")
    pc = full()
    shutil.copytree(pc.root, pc.root.with_name("copia"))
    write(pc / "winners.json", {"30.00": {"winner": "B", "end": 40.0}})
    f = carry(pc)
    write(pc / "winners.json", {})
    assert share.import_(f)["id"] == "p1"
    assert "30.00" in read(pc / "winners.json") and "30.00" not in read(MatchDir("copia") / "winners.json")


def test_traer_con_otro_partido_roto(places):
    places("pc")
    pc = full()
    f = carry(pc)
    for name, bad in (("a_roto", "match.json"), ("b_roto", "meta.json")):
        shutil.copytree(pc.root, pc.root.with_name(name))
        (MatchDir(name) / bad).write_text("{a medias")
    assert share.import_(f)["id"] == "p1"


def change(f: io.BytesIO, files: dict[str, bytes]) -> io.BytesIO:
    """El mismo .padel con algunos ficheros de dentro cambiados."""
    z = zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(f).read("datos.zip")))
    inner, out = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(inner, "w") as o:
        for n in {*z.namelist(), *files}:
            o.writestr(n, files.get(n) if n in files else z.read(n))
    with zipfile.ZipFile(out, "w") as o:
        o.writestr("datos.zip", inner.getvalue())
    return out


@pytest.mark.parametrize("name", ["identity/names.json", "labels.json", "winners.json", "meta.json", "points.json"])
def test_fichero_danado_no_deja_nada_a_medias(places, name):
    places("pc")
    pc = full()
    write(pc / "winners.json", {"30.00": {"winner": "B", "end": 40.0}})
    f = change(carry(pc), {name: b'{"a medi'})
    write(pc / "winners.json", {"30.00": {"winner": "A", "end": 40.0}})
    before = {p: p.read_bytes() for p in pc.root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="dañad"):
        share.import_(f)
    assert before == {p: p.read_bytes() for p in pc.root.rglob("*") if p.is_file()}


def test_parejas_imposibles_no_estropean_el_partido(places):
    places("pc")
    pc = full()
    f = change(carry(pc), {"match.json": json.dumps({"video": "videos.ffconcat", "teams": {"A": ["x"]}}).encode()})
    share.import_(f)
    assert pc.match.teams == {"A": ["Ana", "Bea"], "B": ["Cris", "Dani"]}


def test_la_lista_de_videos_no_apunta_a_ficheros_de_fuera(places):
    """Un .padel ajeno no puede hacer que ffmpeg abra cualquier fichero de este ordenador."""
    places("pc")
    f = change(carry(full()), {"videos.ffconcat": b"ffconcat version 1.0\nfile '/etc/passwd'\nfile '../../x.mp4'\nfile 'http://a/b.mp4'\n",
                               "partido.json": json.dumps({"app": "padel-recortes", "format": 1, "id": "p1", "title": {"a": 1}}).encode()})
    md = places("web")
    share.import_(f)
    assert (md / "videos.ffconcat").read_text() == "ffconcat version 1.0\nfile 'passwd'\nfile 'x.mp4'\nfile 'b.mp4'\n"
    assert isinstance(md.match.title, str)


# ── cola ────────────────────────────────────────────────────────────
def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def test_si_falla_el_registro_el_proceso_no_queda_suelto(data, fake, tmp_path):
    """Con el disco lleno no se puede escribir el registro: el paso se para y no se queda trabajando por su cuenta."""
    pid = tmp_path / "pid"
    fake(f"open({str(pid)!r}, 'w').write(str(os.getpid())); print('hola', flush=True); time.sleep(30)")
    md = make()
    (md / "registro.log").mkdir()                    # abrirlo falla, como con el disco lleno o sin permiso
    pipeline.start(md, ["puntos"])
    wait(lambda: pipeline._job_of("p1")[0] is None)
    assert pipeline.status(md)["steps"]["puntos"]["state"] == "error"
    time.sleep(0.5)
    assert not pid.exists() or not alive(int(pid.read_text()))


def test_sin_poder_guardar_el_estado_la_cola_sigue(data, fake, monkeypatch):
    fake("time.sleep(.3); print('@@ok bien', flush=True)")
    real = pipeline.write_atomic

    def full_disk(path, text):
        if path.parent.name == "p1":
            raise OSError(28, "No space left on device")
        real(path, text)
    monkeypatch.setattr(pipeline, "write_atomic", full_disk)
    make("p1"), make("p2")
    with pipeline._cv:                               # los dos en la cola antes de que empiece ninguno
        pipeline.start(MatchDir("p1"), ["puntos"])
        pipeline.start(MatchDir("p2"), ["puntos"], redo=True)
    wait(lambda: pipeline._job_of("p2")[0] is None, 8)
    assert pipeline._load(MatchDir("p2"))["steps"]["puntos"]["state"] == "hecho"


def test_entre_un_trabajo_y_el_siguiente_hay_trabajo(data, monkeypatch):
    """La ventana se cierra sola «al acabar»: con otro partido esperando turno todavía no se ha acabado."""
    monkeypatch.setattr(pipeline, "_queue", [pipeline.Job(make(), ["puntos"], False)])
    assert pipeline.busy_with() == "p1"


def test_paso_sin_padre_no_empieza(data):
    """Si la aplicación se cierra mientras arranca un paso, el paso no se queda trabajando huérfano."""
    make()
    env = {**os.environ, "PADEL_DATA": str(data), "PADEL_PARENT": "1"}
    r = subprocess.run([sys.executable, "-m", "padel.cli", "paso", "p1", "bola"], env=env, cwd=ROOT, capture_output=True,
                       text=True, start_new_session=True, timeout=30)
    assert "@@" not in r.stdout and r.returncode


def test_ventana_de_otra_sesion(data, monkeypatch):
    """La marca de una ventana que no se cerró bien, con su número ahora en otro programa, no cuenta."""
    from padel import desktop

    monkeypatch.setattr(desktop, "WINDOWS", data / ".ventanas")
    desktop.WINDOWS.mkdir()
    p = subprocess.Popen(["sleep", "20"])
    try:
        (desktop.WINDOWS / str(p.pid)).touch()
        assert not desktop._others()
    finally:
        p.kill()
        p.wait()


# ── resultados ──────────────────────────────────────────────────────
def dead_pid() -> int:
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def test_se_borra_el_video_a_medias(tmp_path):
    """Al cancelar mientras se unen los clips queda un vídeo oculto de varios GB junto al original."""
    from padel.render.cut import _clean_stale

    old, mine = tmp_path / f".puntos.{dead_pid()}.tmp.mp4", tmp_path / f".puntos.{os.getpid()}.tmp.mp4"
    other = tmp_path / ".otro.tmp.mp4"
    for p in (old, mine, other):
        p.touch()
    _clean_stale(tmp_path)
    assert not old.exists() and mine.exists() and other.exists()


def test_cancelar_el_montaje_no_deja_restos(data, fake, tmp_path):
    v = tmp_path / "v.mp4"
    v.touch()
    fake("""
d = os.environ["RESULTADOS"]; os.makedirs(f"{d}/.clips_{os.getpid()}_x"); open(f"{d}/.puntos.{os.getpid()}.tmp.mp4", "w")
print('@@log 5%', flush=True); time.sleep(30)""")
    md = MatchDir("p1")
    md.save_match(Match(video=str(v)))
    d = tmp_path / "v - resultados"
    os.environ["RESULTADOS"] = str(d)
    try:
        pipeline.start(md, ["video"])
        wait(lambda: d.exists() and len(list(d.iterdir())) == 2)
        pipeline.cancel("p1")
        wait(lambda: pipeline._job_of("p1")[0] is None)
    finally:
        del os.environ["RESULTADOS"]
    assert not list(d.iterdir())


def test_dos_partidos_que_empiezan_por_el_mismo_archivo(data, tmp_path):
    """Uno con el primer archivo y otro con los dos: cada uno con sus resultados."""
    from padel.video import write_concat

    v = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
    for p in v:
        p.touch()
    one, two = MatchDir("uno"), MatchDir("dos")
    one.save_match(Match(video=str(v[0])))
    two.root.mkdir()
    two.save_match(Match(video=str(write_concat(v, two / "videos.ffconcat"))))
    d = pipeline.output_dir(one)
    d.mkdir()
    (d / "puntos.mp4").touch()
    write(one / "salida.json", {"dir": str(d), "signature": "x"})
    assert pipeline.output_video(one).exists() and not pipeline.output_video(two).exists()
    assert pipeline.output_dir(two).parent == tmp_path


# ── órdenes ─────────────────────────────────────────────────────────
def test_ingest_force_conserva_los_datos(data, monkeypatch):
    """`padel ingest --force` rehace el audio y el proxy, no los nombres ni el resultado puestos a mano."""
    import pandas as pd
    from typer.testing import CliRunner

    from padel import ingest
    from padel.cli import app
    from padel.perception import audio_hits

    md = make(teams={"A": ["Ana", "Bea"], "B": ["Cris", "Dani"]}, known_result=[(6, 4)], set_times=[(5.0, 9.0)])
    monkeypatch.setattr(ingest, "ingest", lambda *a, **k: None)
    monkeypatch.setattr(audio_hits, "detect_hits", lambda p: pd.DataFrame({"t": [1.0], "z": [1.0]}))
    r = CliRunner().invoke(app, ["ingest", "/otro/v.mp4", "--id", "p1", "--force"])
    assert r.exit_code == 0, r.output
    m = md.match
    assert m.video == "/otro/v.mp4" and m.teams["A"] == ["Ana", "Bea"] and m.known_result == [(6, 4)] and m.set_times == [(5.0, 9.0)]


def test_los_clips_de_bola_etiquetados_no_se_pisan(data, monkeypatch):
    from padel.perception import ball_data

    md = make()
    write(md / "meta.json", {"fps": 25.0, "duration": 100.0})
    write(md / "points.json", {"points": [{"start": s, "end": s + 8.0, "near": True} for s in (10.0, 30.0, 50.0)]})
    done = []
    monkeypatch.setattr(ball_data, "_extract", lambda md, cid, t0, fps: done.append(cid) or 25)
    (md / "ball").mkdir()
    clips = [{"id": i, "t0": s, "n": 25, "fps": 25.0, "kind": "final", "point_start": s} for i, s in (("c000", 10.0), ("c002", 30.0))]
    write(md / "ball" / "clips.json", clips)
    write(md / "ball" / "labels.json", {"c000": {"0": [1, 2]}, "c002": {"0": [3, 4]}})
    with pytest.raises(ValueError, match="etiquetad"):
        ball_data.make_clips(md)
    assert not done
    import pandas as pd

    pd.DataFrame({"t": [55.0], "z": [9.0]}).to_parquet(md / "audio_hits.parquet")
    assert [c["id"] for c in ball_data.add_end_clips(md)] == ["c003"]        # c002 ya es de otro


# ── la web: service worker y página principal ───────────────────────
node = pytest.mark.skipif(not shutil.which("node"), reason="hace falta node")


def js(code: str) -> str:
    r = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, timeout=30, cwd=ROOT / "web")
    assert not r.returncode, r.stderr
    return r.stdout.strip()


SHELL = """
import fs from 'fs'; import vm from 'vm';
const el = () => ({ classList: { add() {} }, style: {}, set onclick(f) {}, append() {} });
const on = {}, files = %s, name = %s;
class W { constructor() { setTimeout(() => this.onmessage({ data: { ready: true } })); }
  postMessage(m) { setTimeout(() => this.onmessage({ data: { n: m.n, status: 200, headers: {}, body: name } })); } }
const dir = { entries: async function* () { for (const [n, size] of files) yield [n, { getFile: async () => ({ size }) }]; } };
const g = { document: { getElementById: el, querySelector: el, createElement: el, body: el() }, location: { hash: '', origin: 'x' }, console,
  addEventListener() {}, window: { WebAssembly: 1 }, setTimeout, Worker: W, Blob, TextEncoder, TextDecoder, URL,
  navigator: { locks: { request: async (n, o, f) => f(name === 'primera' ? {} : null) },
    storage: { getDirectory: async () => ({ getDirectoryHandle: async () => dir }) },
    serviceWorker: { controller: 1, ready: 1, register: async () => {}, addEventListener: (k, f) => { on[k] = f; } } } };
vm.runInNewContext(fs.readFileSync('shell.js', 'utf8'), g);
const send = m => new Promise(ok => on.message({ data: m, ports: [{ postMessage: ok }] }));
"""


@node
def test_la_segunda_pestana_no_contesta_por_la_primera():
    """La segunda pestaña no arranca Python: si el service worker le pregunta a ella, la primera deja de funcionar."""
    out = js(SHELL % ("[]", "process.env.X ?? 'segunda'") +
             "const r = await send({ kind: 'http', method: 'GET', path: '/' }); console.log(JSON.stringify(r)); process.exit()")
    assert json.loads(out).get("skip")
    out = js("""
import fs from 'fs'; import vm from 'vm';
const on = {}, tab = f => ({ url: 'https://x/p/', postMessage: (m, [p]) => p.postMessage(f(m)) });
const g = { location: new URL('https://x/p/sw.js'), URL, Response, MessageChannel, setTimeout, clearTimeout, console,
  addEventListener: (k, f) => { on[k] = f; }, skipWaiting() {} };
let tabs = [];
g.clients = { matchAll: async () => tabs, claim() {} }; g.self = g;
vm.runInNewContext(fs.readFileSync('sw.js', 'utf8'), g);
const get = () => new Promise(ok => on.fetch({ request: { url: 'https://x/p/app/api/matches', method: 'GET', headers: new Headers() }, respondWith: ok }));
const no = tab(() => ({ skip: true, error: 'otra' })), yes = tab(() => ({ status: 200, headers: {}, body: 'bien' }));
for (tabs of [[no, yes], [yes, no], [no]]) { const r = await get(); console.log(r.status, r.status === 200 ? await r.text() : ''); }
process.exit()""")
    assert out.split("\n") == ["200 bien", "200 bien", "500"] or out.split("\n") == ["200 bien", "200 bien", "500 "]


@node
def test_un_video_a_medias_no_cuenta_como_video():
    """Si el navegador se queda sin sitio al guardar el vídeo, queda un fichero vacío: no es «ya tiene vídeo»."""
    out = js(SHELL % ("[['p1', 0], ['p2', 5]]", "'primera'") + """
await new Promise(ok => setTimeout(ok, 200));
console.log(JSON.stringify([await send({ kind: 'video', id: 'p1' }), await send({ kind: 'video', id: 'p2' })])); process.exit()""")
    assert json.loads(out) == [{"blob": None}, {"blob": {"size": 5}}]


# ── el disco se desconecta a mitad: ffmpeg cree que el vídeo se acaba y sale sin error ──
@pytest.fixture
def cut_video(tmp_path):
    """Un vídeo que dice durar 20 s pero solo se puede leer hasta el 10 (ffmpeg no da error)."""
    v = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=20", "-f", "lavfi", "-i",
                    "sine=d=20", "-c:v", "libx264", "-g", "25", "-b:v", "800k", "-c:a", "aac", "-movflags", "+faststart", str(v)], check=True)
    b = v.read_bytes()
    v.write_bytes(b[:len(b) // 2])
    return v


def test_montaje_con_un_punto_leido_a_medias(cut_video, tmp_path, monkeypatch):
    from padel.render import cut

    monkeypatch.setattr(cut, "has_nvenc", lambda: False)
    m, out = Match(video=str(cut_video), teams={}), tmp_path / "o.mp4"
    out.write_bytes(b"el de antes")
    with pytest.raises(cut.CutError, match="desconectado"):
        cut.cut(None, m, out, 20.0, segments=[(2, 4), (8, 14)], progress=lambda _: None)
    assert out.read_bytes() == b"el de antes"
    assert len(cut.cut(None, m, out, 20.0, segments=[(2, 4), (6, 8)], progress=lambda _: None)) == 2


def test_union_con_un_clip_ilegible(tmp_path):
    from padel.render import cut

    files = [tmp_path / f"c{i}.mov" for i in range(3)]
    for f in files:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=3", "-c:v", "libx264", str(f)], check=True)
    files[1].write_bytes(b"")
    with pytest.raises(cut.CutError):
        cut._join(files, [3.0] * 3, tmp_path / "o.mp4")


def test_copia_ligera_cortada(data, cut_video, monkeypatch):
    from padel import ingest

    monkeypatch.setattr(ingest, "has_nvenc", lambda: False)
    md = make()
    md.save_match(Match(video=str(cut_video)))
    write(md / "meta.json", {"duration": 20.0})
    (md / share.LIGHT).write_bytes(b"la de antes")
    with pytest.raises(RuntimeError, match="desconectado"):
        share.make_light(md, lambda _: None)
    assert (md / share.LIGHT).read_bytes() == b"la de antes"


def test_seguir_la_bola_sin_el_video(data, tmp_path, monkeypatch):
    """Los puntos que no se han podido mirar no se dan por hechos."""
    from padel.events import winner
    from padel.perception import ball, ball_track

    with pytest.raises(RuntimeError, match="desconectado"):
        list(ball_track._frames(str(tmp_path / "no.mp4"), 0, 2, (320, 180)))
    md = make()
    write(md / "meta.json", {"duration": 100.0, "fps": 25})
    monkeypatch.setattr(ball, "load_model", lambda: None)
    monkeypatch.setattr(ball_track, "detect_window", lambda md, a, b, m: ([a, a + 1], [[], []]))
    with pytest.raises(RuntimeError, match="desconectado"):
        winner.track_points(md, [{"key": "10.00", "start": 10.0, "end": 20.0}], log=lambda _: None)
    assert not list((md / "ball" / "points").iterdir())


def test_fotos_de_jugadores_con_el_video_cortado(data, monkeypatch):
    import numpy as np
    import pandas as pd

    from padel.perception import identity
    from padel.perception.tables import PLAYER_COLS

    md = make()
    write(md / "meta.json", {"duration": 100.0, "fps": 25, "width": 320, "height": 180, "proxy": [320, 180]})
    (md / "proxy.mp4").touch()
    pts = [{"key": f"{t:.2f}", "start": t, "end": t + 4, "t_serve": t + .5, "serve_near": True} for t in range(0, 100, 10)]
    ts = [x for p in pts for x in (p["t_serve"] - 0.3, p["start"] + 2.0)]
    box = {"conf": .9, "x1": 10., "y1": 10., "x2": 60., "y2": 120., "cx": 5., "cy": 5.}
    pd.DataFrame([{**{c: 0 for c in PLAYER_COLS}, **box, "t": t, "kp": b""} for t in ts]).to_parquet(md / "players.parquet")
    end = [30.0]
    monkeypatch.setattr(identity, "_frame", lambda md, t, size: np.zeros((180, 320, 3), np.uint8) if t < end[0] else None)
    (md / "identity").mkdir()
    (md / "identity" / "crops.parquet").write_bytes(b"lo de antes")
    with pytest.raises(RuntimeError, match="cortado"):
        identity.collect(md, pts)
    assert (md / "identity" / "crops.parquet").read_bytes() == b"lo de antes"
    end[0] = 91.0                                  # solo falta uno, al final: vale
    assert len(identity.collect(md, pts)) == 19


def test_jugadores_sin_los_ultimos_minutos(match_with_video, monkeypatch):  # noqa: F811
    """Perder el último 7 % del partido tampoco vale."""
    import numpy as np

    from padel.perception import players

    monkeypatch.setattr(players, "_frames", lambda v, w, h, fps, until=None: ((i, np.zeros((h, w, 3), np.uint8)) for i in range(560)))
    with pytest.raises(RuntimeError, match="se corta en el minuto"):
        run_players(match_with_video, duration=600 / players.ANALYSIS_FPS)


def test_un_punto_confirmado_no_se_pierde_al_volver_a_detectar(data):
    from padel import review

    md = full()
    write(md / "points.json", {"points": [{"start": 100.0, "end": 110.0, "p_serve": 1.0, "p_ok": .9}]})
    write(md / "review.json", {"50.00": {"verdict": "ok", "orig_end": 58.0}, "70.00": {"verdict": "no", "orig_end": 75.0},
                               "98.00": {"verdict": "ok", "orig_end": 103.0}})
    m = md.match
    m.set_times, m.non_scoring = [], []
    md.save_match(m)
    assert review.apply(md) == [(50.0, 58.0), (100.0, 110.0)]


def test_se_pregunta_por_los_puntos_poco_seguros(data):
    from padel import review

    md = full()
    write(md / "review.json", {})
    write(md / "points.json", {"points": [
        {"start": 10.0, "end": 20.0, "p_serve": .05, "p_ok": .95}, {"start": 30.0, "end": 40.0, "p_serve": 1.0, "p_ok": .4},
        {"start": 50.0, "end": 58.0, "p_serve": .05},                       # de una versión anterior
        {"start": 60.0, "end": 70.0, "p_serve": .01, "p_ok": .95}]})      # no se ha visto el saque
    m = md.match
    m.set_times, m.non_scoring = [], []
    md.save_match(m)
    assert [d["start"] for d in review.doubts(md)] == [30.0, 50.0, 60.0]


def test_medio_rally_se_une_al_punto_anterior(data):
    from padel import review
    from padel.events import labels

    md = full()
    write(md / "review.json", {})
    pts = [{"start": a, "end": b, "p_serve": s, "p_ok": .9} for a, b, s in ((10.0, 20.0, .9), (27.0, 35.0, .01), (38.0, 44.0, .01), (60.0, 70.0, .9))]
    write(md / "points.json", {"points": pts})
    m = md.match
    m.set_times, m.non_scoring = [], []
    md.save_match(m)
    review.put(md, "27.00", {"verdict": "join"})
    assert [d["blind"] for d in review.doubts(md)] == [True, True]
    assert review.apply(md) == [(10.0, 35.0), (38.0, 44.0), (60.0, 70.0)] and labels.from_review(md) is None
    review.put(md, "38.00", {"verdict": "join"})
    assert review.apply(md) == [(10.0, 44.0), (60.0, 70.0)]
    write(md / "points.json", {"points": [{**pts[0], "end": 36.0}, *pts[2:]]})       # al volver a detectar ya sale entero
    assert review.apply(md) == [(10.0, 44.0), (60.0, 70.0)]
    write(md / "points.json", {"points": [pts[1], pts[3]]})                          # no hay ninguno antes
    assert review.apply(md) == [(27.0, 35.0), (60.0, 70.0)]
    assert review.start_here(md, 29.0) == "27.00" and review.apply(md)[0] == (29.0, 35.0)


def test_un_punto_que_quiza_falta_solo_cuenta_si_se_dice_que_si(data):
    from padel import review
    from padel.events import labels

    md = full()
    write(md / "review.json", {})
    write(md / "points.json", {"points": [{"start": 10.0, "end": 20.0, "p_serve": .9, "p_ok": .95}], "maybe": [{"start": 40.0, "end": 46.0}]})
    m = md.match
    m.set_times, m.non_scoring = [], []
    md.save_match(m)
    d, = review.doubts(md)
    assert d["maybe"] and d["key"] == "40.00" and d["answer"] is None and review.apply(md) == [(10.0, 20.0)]
    review.put(md, d["key"], {"verdict": "ok"})
    assert review.apply(md) == [(10.0, 20.0), (40.0, 46.0)] and review.doubts(md)[0]["answer"]
    review.put(md, d["key"], {"verdict": "ok", "start": 41.5, "end": 45.0})
    assert review.apply(md) == [(10.0, 20.0), (41.5, 45.0)] and len(review.doubts(md)) == 1
    review.put(md, d["key"], {"verdict": "no"})
    assert review.apply(md) == [(10.0, 20.0)] and labels.from_review(md).rallies == []
    review.put(md, d["key"], None)
    assert review.load(md) == {} and review.doubts(md)[0]["answer"] is None


def test_dos_programas_no_analizan_a_la_vez_el_mismo_partido(data, monkeypatch, capsys):
    from padel import pipeline

    md, alone = make(), pipeline._alone
    monkeypatch.setitem(pipeline.RUN, "pista", lambda *a: "bien")
    monkeypatch.setattr(pipeline, "_alone", lambda md: alone(md, wait=0))
    with alone(md):
        assert pipeline.run_step(md, "pista", False) == 1
    assert "otra ventana" in capsys.readouterr().out
    assert pipeline.run_step(md, "pista", False) == 0          # al acabar el otro, ya se puede


def test_si_se_vuelve_a_sacar_el_sonido_se_vuelven_a_buscar_los_golpes(data, monkeypatch):
    import os

    import pandas as pd

    from padel import pipeline
    from padel.perception import audio_hits

    md, n = make(), []
    monkeypatch.setattr(audio_hits, "detect_hits", lambda p: n.append(p) or pd.DataFrame({"t": [1.0], "z": [1.0]}))
    for f in ("audio.wav", "proxy.mp4"):
        (md / f).write_bytes(b"x")
    pipeline._ingest(md, False, print)
    pipeline._ingest(md, False, print)
    assert len(n) == 1
    os.utime(md / "audio.wav", (2e9, 2e9))
    pipeline._ingest(md, False, print)
    assert len(n) == 2
