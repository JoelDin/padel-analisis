"""Partido de ejemplo para la versión web: jugadores inventados que se mueven por una pista dibujada.

    python web/ejemplo.py salida.padel

Se simula el partido punto a punto (saque, golpes, quién gana) y de ahí salen los datos que daría el análisis de un
vídeo real y un vídeo de dibujo, para poder probar la aplicación entera sin tener ninguno.
"""

import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

W, H, FPS = 640, 360, 20
GAMES = 14
NAMES = {"A": ["Alba", "Bruno"], "B": ["Carla", "Dani"]}
COLORS = {"Alba": (60, 90, 235), "Bruno": (60, 200, 245), "Carla": (90, 200, 90), "Dani": (230, 120, 200)}


def simulate(rnd):
    """[(inicio, fin, trayectorias {jugador: [(t, x, y)]}, golpes [t], bola [(t, x, y)], respuesta)]"""
    from padel.config import Rules
    from padel.scoring.engine import initial

    score, t, out, turn = initial(Rules(golden_point=True), "A"), 6.0, [], {"A": 0, "B": 0}
    games = 0
    while games < GAMES and not score.finished:
        team, near_a = score.server_team, not score.sides_swapped
        near = (team == "A") == near_a
        server = NAMES[team][turn[team] % 2]
        partner = next(n for n in NAMES[team] if n != server)
        rest = NAMES["B" if team == "A" else "A"]
        even = sum(score.points) % 2 == 0
        Y = lambda y, n=near: y if n else 20 - y           # y medida desde el fondo del que saca
        X = lambda x, n=near: x if n else 10 - x
        sx = 6.3 if even else 3.7
        home = {server: (X(sx), Y(0.4)), partner: (X(10 - sx), Y(7.6)), rest[0]: (X(2.4), Y(18.2)), rest[1]: (X(7.6), Y(18.2))}
        n = rnd.randint(3, 11)
        hits = [t]
        for _ in range(n):
            hits.append(hits[-1] + rnd.uniform(0.85, 1.45))
        end = hits[-1] + 0.9
        tracks, ball = {k: [(t - 2.5, *v), (t + 0.3, *v)] for k, v in home.items()}, []
        side = True                                        # golpea el lado que saca
        who = server
        for i, h in enumerate(hits):
            if i:
                pair = [server, partner] if side else rest
                who = rnd.choice(pair)
                y = rnd.uniform(1.5, 7.5)
                pos = (rnd.uniform(1, 9), Y(y) if side else Y(20 - y))
                tracks[who].append((h, *pos))
            x, y = tracks[who][-1][1:] if i else home[server]
            ball.append((h, x, y))
            side = not side
        last_team = team if (len(hits) - 1) % 2 == 0 else ("B" if team == "A" else "A")
        how = rnd.choices(["winner", "error", "smash"], [4, 5, 2])[0]
        win = last_team if how != "error" else ("B" if last_team == "A" else "A")
        ball.append((end, rnd.uniform(1, 9), 1.0 if ball[-1][2] > 10 else 19.0))
        out.append((t - 0.15, end, tracks, hits, ball, {"winner": win, "by": who, "end_type": how}))
        before = (score.games, score.sets)
        score = score.point(win)
        if (score.games, score.sets) != before:
            turn[team] += 1
            games += 1
        t = end + rnd.uniform(4.5, 6.5)
    return out, t


def at(track, t):
    from bisect import bisect_right

    i = bisect_right([p[0] for p in track], t)
    if i == 0:
        return track[0][1:]
    if i == len(track):
        return track[-1][1:]
    (t0, x0, y0), (t1, x1, y1) = track[i - 1], track[i]
    k = (t - t0) / max(t1 - t0, 1e-6)
    return x0 + (x1 - x0) * k, y0 + (y1 - y0) * k


def main(dest: Path) -> None:
    import json

    import cv2
    import numpy as np
    import pandas as pd

    from padel import share
    from padel.config import Match, MatchDir, Rules

    rnd = random.Random(7)
    pts, total = simulate(rnd)
    md = MatchDir("ejemplo")
    md.save_match(Match(video="ejemplo.mp4", title="Partido de ejemplo", teams=NAMES, rules=Rules(golden_point=True), first_server_team="A"))
    (md / "meta.json").write_text(json.dumps({"duration": total, "fps": FPS, "width": W, "height": H, "codec": "h264", "audio": True, "proxy": [W, H]}))
    # cámara elevada detrás del fondo cercano
    world = np.float32([[0, 0], [10, 0], [10, 20], [0, 20]])
    img = np.float32([[55, 335], [585, 335], [425, 95], [215, 95]])
    G = cv2.getPerspectiveTransform(world, img)
    pix = lambda x, y: tuple(int(round(v)) for v in cv2.perspectiveTransform(np.float32([[[x, y]]]), G)[0, 0])
    bg = np.full((H, W, 3), (46, 34, 24), np.uint8)
    cv2.fillConvexPoly(bg, img.astype(np.int32), (170, 96, 32), cv2.LINE_AA)
    for a, b in [((0, 0), (10, 0)), ((0, 20), (10, 20)), ((0, 0), (0, 20)), ((10, 0), (10, 20)), ((0, 3.05), (10, 3.05)), ((0, 16.95), (10, 16.95)), ((5, 3.05), (5, 16.95))]:
        cv2.line(bg, pix(*a), pix(*b), (235, 235, 235), 2, cv2.LINE_AA)
    n0, n1 = pix(0, 10), pix(10, 10)
    cv2.rectangle(bg, (n0[0], n0[1] - 22), n1, (90, 70, 50), 1)
    cv2.line(bg, (n0[0], n0[1] - 22), (n1[0], n1[1] - 22), (240, 240, 240), 2)
    cv2.imwrite(str(md / "background.jpg"), bg)
    Hinv = np.linalg.inv(G)
    (md / "court.json").write_text(json.dumps({"points": {}, "H_img_to_court": (Hinv / Hinv[2, 2]).tolist(), "auto": "manual"}))

    (md / "points.json").write_text(json.dumps({"points": [{"start": round(a, 3), "end": round(b, 3), "p_serve": 0.95} for a, b, *_ in pts]}))
    # los dos primeros juegos, ya respondidos; el resto, para quien lo pruebe
    (md / "winners.json").write_text(json.dumps({f"{a:.2f}": {**ans, "end": round(b, 2)} for a, b, _, _, _, ans in pts[:12]}, ensure_ascii=False))
    pd.DataFrame({"t": [h for p in pts for h in p[3]], "z": 20.0}).to_parquet(md / "audio_hits.parquet")
    rows = []
    for a, b, tracks, *_ in pts:
        for t in np.arange(a - 2.0, b + 0.3, 1 / 7.5):
            for tr in tracks.values():
                x, y = at(tr, t)
                fx, fy = pix(x, y)
                h = 30 + (fy - 95) * 0.22
                rows.append({"t": round(float(t), 4), "conf": 0.9, "src": 0, "x1": fx - h / 5, "y1": fy - h, "x2": fx + h / 5, "y2": float(fy), "fx": float(fx), "fy": float(fy), "cx": x, "cy": y})
    pd.DataFrame(rows).sort_values("t", ignore_index=True).to_parquet(md / "players.parquet")

    # sonido: un «toc» en cada golpe
    sr = 16000
    wav = np.zeros(int(total * sr), np.float32)
    toc = np.exp(-np.arange(1200) / 140) * np.sin(np.arange(1200) * 0.55)
    for p in pts:
        for h in p[3]:
            i = int(h * sr)
            wav[i:i + 1200] += toc[:max(0, len(wav) - i)][:1200] * 0.6
    snd = md / "s.raw"
    snd.write_bytes((wav * 32000).astype(np.int16).tobytes())
    enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", str(snd), "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "29", "-g", "40", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "32k", "-shortest", "-movflags", "+faststart", str(md / share.LIGHT)], stdin=subprocess.PIPE)
    k = 0
    for f in range(int(total * FPS)):
        t = f / FPS
        while k + 1 < len(pts) and t > pts[k + 1][0] - 2.2:
            k += 1
        a, b, tracks, hits, ball, _ = pts[k]
        im = bg.copy()
        for n, tr in sorted(tracks.items(), key=lambda kv: -at(kv[1], t)[1]):
            x, y = at(tr, t)
            fx, fy = pix(x, y)
            h = 30 + (fy - 95) * 0.22
            cv2.ellipse(im, (fx, fy), (int(h / 4), int(h / 12)), 0, 0, 360, (90, 55, 20), -1, cv2.LINE_AA)
            cv2.line(im, (fx, int(fy - h * 0.12)), (fx, int(fy - h * 0.62)), COLORS[n], max(4, int(h / 4)), cv2.LINE_AA)
            cv2.circle(im, (fx, int(fy - h * 0.85)), max(3, int(h / 8)), (170, 200, 235), -1, cv2.LINE_AA)
            cv2.putText(im, n, (fx - 5 * len(n), int(fy - h - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        if hits[0] - 0.1 <= t <= b:
            x, y = at(ball, t)
            j = max(0, sum(h <= t for h in hits) - 1)
            nxt = hits[j + 1] if j + 1 < len(hits) else b
            z = 4 * max(0.0, min(1.0, (t - hits[j]) / max(nxt - hits[j], 0.1)))
            fx, fy = pix(x, y)
            cv2.circle(im, (fx, int(fy - 14 - 34 * z * (1 - z / 4))), 4, (70, 240, 225), -1, cv2.LINE_AA)
        enc.stdin.write(im.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg ha fallado")
    share.export(md, video=True).replace(dest) if dest.parent.stat().st_dev == md.root.stat().st_dev else dest.write_bytes(share.export(md, video=True).read_bytes())
    print(f"{dest.name}: {len(pts)} puntos, {total / 60:.1f} min, {dest.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".ej") as d:
        os.environ["PADEL_DATA"] = d
        main(out)
