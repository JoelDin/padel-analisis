"""Montaje del vídeo: tiempos de los clips, tamaño del marcador y fallos (con vídeos sintéticos diminutos)."""
import json
import shutil
import subprocess

import pytest

from padel.config import Match
from padel.render import cut as C
from padel.render import scoreboard
from padel.scoring.engine import initial, replay
from padel.stats import build_points
from padel.video import write_concat

TEAMS = {"A": ["Ana", "Bea"], "B": ["Cris", "Dani"]}


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(C, "has_nvenc", lambda: False)


def _video(path, secs=6, size="320x180", rate="30", sound=True):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}:duration={secs}",
                    *(["-f", "lavfi", "-i", f"sine=440:duration={secs}", "-c:a", "aac"] if sound else []),
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _streams(path) -> dict:
    out = json.loads(subprocess.run(["ffprobe", "-v", "error", "-of", "json", "-show_streams", str(path)],
                                    capture_output=True, text=True, check=True).stdout)["streams"]
    return {s["codec_type"]: s for s in out}


def _points(match, spans):
    return build_points([{"start": a, "end": b, "winner": "A"} for a, b in spans], match)


def test_plan_no_overlaps_nor_empty_clips():
    segs = [(1, 5), (5.2, 9), (6, 8), (12, 12), (20, 18), (29.8, 31), (40, 45)]     # rozados, uno dentro de otro, vacíos, tras el final
    clips = C.plan_plain(segs, 30.0)
    assert all(c.t1 - c.t0 >= C.MIN_CLIP_S and c.t1 <= 30.0 for c in clips)
    assert all(a.t1 <= b.t0 for a, b in zip(clips, clips[1:]))
    assert len(clips) == 5


def test_new_score_is_seen_before_the_cut_and_the_last_one_longer(tmp_path):
    m = Match(video="x", teams=TEAMS)
    clips = C.plan_clips(_points(m, [(1, 5), (8, 12), (20, 25)]), tmp_path, m, 60.0)
    assert all(c.t1 - c.t0 - c.switch >= C.SHOW_S - 1e-6 for c in clips)
    assert clips[-1].t1 == pytest.approx(25 + C.LAST_S)


def test_scoreboard_scales_with_the_video():
    assert C.scoreboard_scale(1920, 1080) == 1 and C.scoreboard_scale(1280, 720) == pytest.approx(2 / 3)
    assert C.scoreboard_scale(2688, 2016) == pytest.approx(1.4)
    s = initial(Match(video="x").rules)
    one, two = scoreboard.render(s, TEAMS), scoreboard.render(s, TEAMS, 2.0)
    assert abs(two.width - 2 * one.width) <= 2 and abs(two.height - 2 * one.height) <= 2


def test_long_names_stay_inside_the_box():
    names = {"A": ["Maximiliano Fernández de la Vega", "Ñ"], "B": ["Bartolomé", "José María García-Peña"]}
    labels, font = scoreboard._fit(names, 300, 24)
    assert max(font.getlength(x) for x in labels.values()) <= 300
    assert "/ Ñ" in labels["A"]                                    # el corto no se recorta
    same, f = scoreboard._fit(TEAMS, 300, 24)
    assert same["A"] == "ANA / BEA" and f.size == 24


def test_scoreboard_font_fallback(monkeypatch):
    monkeypatch.setattr(scoreboard, "FONTS", ["/no/existe.otf"])
    monkeypatch.setattr(scoreboard.Path, "home", lambda: scoreboard.Path("/no/existe"))
    scoreboard._font_path.cache_clear(), scoreboard._font.cache_clear()
    try:
        assert "DejaVu" in scoreboard._font_path()
        end = replay(initial(Match(video="x").rules), "AAAA" * 12)[-1]
        assert scoreboard.render(end, TEAMS).width > 300           # partido terminado: solo los sets
    finally:
        scoreboard._font_path.cache_clear(), scoreboard._font.cache_clear()


def test_cut_with_sound_is_exact_and_leaves_nothing_behind(tmp_path):
    v = _video(tmp_path / "v.mp4", 12, rate="30000/1001")
    m = Match(video=str(v), teams=TEAMS)
    msgs, out = [], tmp_path / "res" / "puntos.mp4"
    clips = C.cut(_points(m, [(1, 2.3), (4, 5.7), (8, 9.1)]), m, out, 12.0, progress=msgs.append)
    st = _streams(out)
    total = sum(c.t1 - c.t0 for c in clips)
    assert float(st["video"]["duration"]) == pytest.approx(total, abs=0.02)
    assert float(st["audio"]["duration"]) == pytest.approx(total, abs=0.03)
    assert [x.strip() for x in msgs if "clips" in x and "/" in x] == ["1/3 clips", "2/3 clips", "3/3 clips"]
    assert [p.name for p in out.parent.iterdir()] == ["puntos.mp4"]


def test_cut_without_sound_and_mixed(tmp_path):
    mute, loud = _video(tmp_path / "a.mp4", 4, sound=False), _video(tmp_path / "b.mp4", 4)
    C.cut(None, Match(video=str(mute)), tmp_path / "o1.mp4", 4.0, segments=[(1, 2)], progress=lambda _: None)
    assert "audio" not in _streams(tmp_path / "o1.mp4")
    lst = write_concat([mute, loud], tmp_path / "videos.ffconcat")
    C.cut(None, Match(video=str(lst)), tmp_path / "o2.mp4", 8.0, segments=[(1, 2), (5, 6)], progress=lambda _: None)
    st = _streams(tmp_path / "o2.mp4")
    assert float(st["audio"]["duration"]) == pytest.approx(float(st["video"]["duration"]), abs=0.05)


def test_failure_keeps_the_previous_video(tmp_path, monkeypatch):
    v, out = _video(tmp_path / "v.mp4", 6, sound=False), tmp_path / "puntos.mp4"
    out.write_bytes(b"el de antes")
    m = Match(video=str(v))
    real = C._run
    monkeypatch.setattr(C, "_run", lambda cmd: real([*cmd[:-1], "-inventado", cmd[-1]]))
    with pytest.raises(C.CutError, match="punto 1"):
        C.cut(None, m, out, 6.0, segments=[(1, 2)], progress=lambda _: None)
    assert out.read_bytes() == b"el de antes" and sorted(p.name for p in tmp_path.iterdir()) == ["puntos.mp4", "v.mp4"]


def test_gpu_failure_falls_back_to_cpu(tmp_path, monkeypatch):
    v, seen = _video(tmp_path / "v.mp4", 6), []
    monkeypatch.setattr(C, "has_nvenc", lambda: True)
    real = C._encode

    def encode(video, clip, out, fmt):
        if fmt.gpu:
            raise C.CutError("sin memoria")
        real(video, clip, out, fmt)
    monkeypatch.setattr(C, "_encode", encode)
    C.cut(None, Match(video=str(v)), tmp_path / "o.mp4", 6.0, segments=[(1, 2), (3, 4)], progress=seen.append)
    assert any("procesador" in x for x in seen) and (tmp_path / "o.mp4").exists()


def test_clear_errors_before_starting(tmp_path, monkeypatch):
    v = _video(tmp_path / "v.mp4", 3)
    m = Match(video=str(v))
    with pytest.raises(C.CutError, match="no se encuentra"):
        C.cut(None, Match(video=str(tmp_path / "no.mp4")), tmp_path / "o.mp4", 3.0, segments=[(1, 2)])
    with pytest.raises(C.CutError, match="mismo archivo"):
        C.cut(None, m, v, 3.0, segments=[(1, 2)])
    with pytest.raises(C.CutError, match="ningún punto"):
        C.cut(None, m, tmp_path / "o.mp4", 3.0, segments=[])
    monkeypatch.setattr(C.shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(10**12, 10**12, 10**6))
    with pytest.raises(C.CutError, match="no hay sitio"):
        C.cut(None, m, tmp_path / "o.mp4", 3.0, segments=[(1, 2)])
    assert not (tmp_path / "o.mp4").exists()


def test_stale_clips_are_removed(tmp_path):
    (tmp_path / ".clips_999999999_x").mkdir()
    (tmp_path / f".clips_{C.os.getpid()}_x").mkdir()
    C._clean_stale(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [f".clips_{C.os.getpid()}_x"]
