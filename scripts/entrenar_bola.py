"""Entrenamiento largo del detector de bola: compara recetas con validación cruzada y se queda con la mejor.

    python scripts/entrenar_bola.py CARPETA [--hasta 2026-01-31T09:30] [--videos CARPETA_VIDEOS] [--prueba]

Al acabar, `--instalar` pone el candidato en el programa (y guarda el anterior en models/ball_anterior.pt).

Se puede cortar en cualquier momento: guarda cada época y al volver a lanzarlo sigue por donde iba. No escribe en
data/ ni toca models/ball.pt (salvo con --instalar): deja en CARPETA los modelos, `informe.md` y el candidato (`candidato.pt`).

- Los clips etiquetados a mano se reparten en 3 grupos; cada modelo se examina solo con el grupo que no ha visto.
- Etiquetas automáticas: el modelo de cada grupo busca la bola en partidos sin etiquetar, y solo se aceptan las
  posiciones que encajan en una trayectoria. Nunca salen del partido con el que se examina.
"""

import argparse
import datetime as dt
import json
import random
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from padel.config import MatchDir
from padel.perception.ball import MODEL_PATH, BallNet, heatmap, labeled_samples, load_model, save_model, wbce
from padel.perception.ball_track import candidates
from padel.video import parts, probe

FOLDS = 3
CROP = (768, 576)                 # ancho, alto de los recortes para entrenar
TOL = 6.0                         # px (a 1280 de ancho) para dar por buena la posición
THRS = np.round(np.arange(0.1, 0.91, 0.05), 2)
CLIP = 27
cv2.setNumThreads(1)


@dataclass(frozen=True)
class Cfg:
    name: str
    width: int = 1920             # ancho al que se mira el fotograma
    channels: int = 24
    epochs: int = 20
    old: bool = False             # receta actual: solo espejo y brillo
    pseudo: int = 0               # ronda de etiquetas automáticas (0 = sin ellas)
    teacher: str = ""             # con qué receta se han sacado
    seed: int = 0


@dataclass(frozen=True)
class Sample:
    clip: str                     # carpeta de los fotogramas
    k: int
    n: int
    xy: tuple[float, float] | None   # px a 1280 de ancho
    fps: float


def log(*a) -> None:
    print(dt.datetime.now().strftime("%d %H:%M:%S"), *a, flush=True)


def save_json(p: Path, d) -> None:
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    t.replace(p)


# ── datos ───────────────────────────────────────────────────────────
def labelled() -> list[Sample]:
    out = []
    for md in MatchDir.all():
        if not (md / "ball/labels.json").exists():
            continue
        clips = {c["id"]: c for c in json.loads((md / "ball/clips.json").read_text())}
        for c, k, xy in labeled_samples(md):
            d = md / "ball/frames" / c
            if d.is_dir() and k < clips[c]["n"]:
                out.append(Sample(str(d), k, clips[c]["n"], xy, clips[c]["fps"]))
    return out


def split(S: list[Sample], fold: int) -> tuple[list[Sample], list[Sample]]:
    clips = sorted({s.clip for s in S})
    random.Random(0).shuffle(clips)
    test = {c for i, c in enumerate(clips) if i % FOLDS == fold}
    return [s for s in S if s.clip not in test], [s for s in S if s.clip in test]


def read(clip: str, k: int, n: int, width: int) -> np.ndarray:
    k = min(max(k, 0), n - 1)
    f = cv2.imread(f"{clip}/{k:02d}.jpg")
    if f is None:
        raise FileNotFoundError(f"{clip}/{k:02d}.jpg")
    h = int(round(f.shape[0] * width / f.shape[1]))
    return f if f.shape[1] == width else cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA)


class Train(torch.utils.data.Dataset):
    def __init__(self, S: list[Sample], cfg: Cfg):
        self.S, self.cfg = S, cfg

    def __len__(self):
        return len(self.S)

    def __getitem__(self, i):
        s, cfg, r = self.S[i], self.cfg, random
        step = 1 if cfg.old or s.fps < 40 else r.choice((1, 2))       # a 50 fps, la bola se mueve la mitad: se imitan los 25
        order = (-step, 0, step) if cfg.old or r.random() < 0.7 else (step, 0, -step)
        F = [read(s.clip, s.k + d, s.n, cfg.width) for d in order]
        z = cfg.width / 1280
        xy = (s.xy[0] * z, s.xy[1] * z) if s.xy else None
        cw, ch = CROP
        zoom = 1.0 if cfg.old else r.uniform(0.8, 1.25)
        w, h = min(F[0].shape[1], round(cw / zoom)), min(F[0].shape[0], round(ch / zoom))
        W, H = F[0].shape[1], F[0].shape[0]
        x0, y0 = r.randint(0, W - w), r.randint(0, H - h)
        if xy and (cfg.old or r.random() < 0.85):                      # casi siempre, con la bola dentro
            x0 = r.randint(max(0, min(W - w, int(xy[0]) + 12 - w)), max(0, min(W - w, int(xy[0]) - 12)))
            y0 = r.randint(max(0, min(H - h, int(xy[1]) + 12 - h)), max(0, min(H - h, int(xy[1]) - 12)))
        F = [f[y0:y0 + h, x0:x0 + w] for f in F]
        if (w, h) != (cw, ch):
            F = [cv2.resize(f, (cw, ch), interpolation=cv2.INTER_LINEAR) for f in F]
        if xy:
            xy = ((xy[0] - x0) * cw / w, (xy[1] - y0) * ch / h)
            if not (0 <= xy[0] < cw and 0 <= xy[1] < ch):
                xy = None
        x = np.stack(F).astype(np.float32)
        x *= r.uniform(0.75, 1.3) if cfg.old else r.uniform(0.6, 1.4)
        if not cfg.old:
            x *= np.array([r.uniform(0.92, 1.08) for _ in range(3)], np.float32)
            if r.random() < 0.3:
                x += np.random.normal(0, r.uniform(1, 6), x.shape).astype(np.float32)
        if r.random() < 0.5:
            x = x[:, :, ::-1]
            xy = (cw - 1 - xy[0], xy[1]) if xy else None
        x = np.clip(x, 0, 255)[..., ::-1].transpose(0, 3, 1, 2).reshape(9, ch, cw) / 255.0
        return torch.from_numpy(np.ascontiguousarray(x, np.float32)), torch.from_numpy(heatmap(xy, (cw, ch)))


class Frames(torch.utils.data.Dataset):
    """Fotogramas enteros, para examinar y para buscar la bola."""

    def __init__(self, S: list[Sample], width: int):
        self.S, self.width = S, width

    def __len__(self):
        return len(self.S)

    def __getitem__(self, i):
        s = self.S[i]
        x = np.stack([read(s.clip, s.k + d, s.n, self.width) for d in (-1, 0, 1)]).astype(np.float32)
        x = x[..., ::-1].transpose(0, 3, 1, 2).reshape(9, *x.shape[1:3]) / 255.0
        pad = -x.shape[1] % 32
        return i, torch.from_numpy(np.pad(x, ((0, 0), (0, pad), (0, 0))))


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


@torch.no_grad()
def search(model, S: list[Sample], width: int, thr: float = 0.1) -> list[list[tuple[float, float, float]]]:
    """Candidatas de cada fotograma, en px a 1280 de ancho."""
    out: list = [None] * len(S)
    dl = torch.utils.data.DataLoader(Frames(S, width), batch_size=1, num_workers=2)
    model.eval()
    for i, x in dl:
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.sigmoid(model(x.cuda(non_blocking=True))).float()[0]
        out[int(i)] = [(a * 1280 / width, b * 1280 / width, c) for a, b, c in candidates(p, thr, 6)]
    return out


# ── entrenar ────────────────────────────────────────────────────────
def fit(cfg: Cfg, S: list[Sample], extra: list[Sample], d: Path) -> BallNet:
    """Entrena (o sigue) y devuelve el modelo. Guarda el estado en cada época."""
    d.mkdir(parents=True, exist_ok=True)
    seed = cfg.seed * 1000 + 7
    torch.manual_seed(seed)
    model = BallNet(cfg.channels).cuda().to(memory_format=torch.channels_last)
    ema = BallNet(cfg.channels).cuda().eval()
    ema.load_state_dict(model.state_dict())
    if (d / "modelo.pt").exists():
        ema.load_state_dict(torch.load(d / "modelo.pt", map_location="cuda", weights_only=True))
        return ema
    n_extra = min(len(extra), len(S))
    batch = 4
    steps = (len(S) + n_extra) // batch
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=cfg.epochs * steps + 1)
    scaler = torch.amp.GradScaler()
    ep0, ck = 0, d / "estado.pt"
    if ck.exists():
        try:
            c = torch.load(ck, map_location="cuda", weights_only=True)
            model.load_state_dict(c["model"]), ema.load_state_dict(c["ema"]), opt.load_state_dict(c["opt"])
            sched.load_state_dict(c["sched"]), scaler.load_state_dict(c["scaler"])
            ep0 = c["ep"]
            log(f"  sigue en la época {ep0 + 1}")
        except Exception as e:
            log("  estado dañado, empieza de nuevo:", e)
    for ep in range(ep0, cfg.epochs):
        rnd = random.Random(seed + ep)
        part = S + rnd.sample(extra, n_extra)
        rnd.shuffle(part)
        torch.manual_seed(seed + ep)
        dl = torch.utils.data.DataLoader(Train(part, cfg), batch_size=batch, num_workers=3, drop_last=True, pin_memory=True,
                                         prefetch_factor=2, worker_init_fn=seed_worker)
        model.train()
        tot, t = 0.0, time.time()
        for x, hm in dl:
            x, hm = x.cuda(non_blocking=True).to(memory_format=torch.channels_last), hm.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                y = model(x)
            loss = wbce(y.float(), hm)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                m = min(0.998, (sched.last_epoch + 1) / (sched.last_epoch + 10))
                for a, b in zip(ema.state_dict().values(), model.state_dict().values()):
                    a.lerp_(b, 1 - m) if a.is_floating_point() else a.copy_(b)
            tot += loss.item()
        if not np.isfinite(tot):
            ck.unlink(missing_ok=True)
            raise RuntimeError("la pérdida se ha ido a infinito")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "ep": ep + 1}, ck.with_suffix(".tmp"))
        ck.with_suffix(".tmp").replace(ck)
        log(f"  {d.name} época {ep + 1}/{cfg.epochs} pérdida {tot / steps * 1e5:.2f}  {time.time() - t:.0f} s  "
            f"GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    torch.save(ema.state_dict(), d / "modelo.tmp")
    (d / "modelo.tmp").replace(d / "modelo.pt")
    ck.unlink(missing_ok=True)
    return ema


# ── examinar ────────────────────────────────────────────────────────
def grade(S: list[Sample], C: list) -> list[dict]:
    """Por fotograma: si hay bola, puntuación de la mejor candidata y si acierta; y si alguna de las 6 acierta."""
    out = []
    for s, c in zip(S, C):
        ok = [bool(s.xy) and float(np.hypot(x - s.xy[0], y - s.xy[1])) <= TOL for x, y, _ in c]
        out.append({"clip": s.clip, "bola": s.xy is not None, "y": s.xy[1] if s.xy else None,
                    "p": c[0][2] if c else 0.0, "ok": ok[0] if ok else False, "alguna": any(ok)})
    return out


def f1(R: list[dict], thr: float) -> tuple[float, float, float]:
    tp = sum(r["bola"] and r["ok"] and r["p"] >= thr for r in R)
    said, balls = sum(r["p"] >= thr for r in R), sum(r["bola"] for r in R)
    p, q = tp / max(said, 1), tp / max(balls, 1)
    return 2 * p * q / max(p + q, 1e-9), p, q


def summary(R: list[dict]) -> dict:
    best = max(THRS, key=lambda t: f1(R, t)[0])
    f, p, q = f1(R, best)
    B = [r for r in R if r["bola"]]
    mid = np.median([r["y"] for r in B])
    far = [r for r in B if r["y"] < mid]
    return {"f1": f, "precision": p, "recall": q, "umbral": float(best), "f1_05": f1(R, 0.5)[0],
            "alguna": np.mean([r["alguna"] for r in B]), "fondo": np.mean([r["alguna"] for r in far]), "n": len(R)}


def compare(A: list[dict], B: list[dict], n: int = 1000) -> tuple[float, float, float]:
    """Diferencia de F1 (B − A) y su intervalo del 95 %, remuestreando clips."""
    clips = sorted({r["clip"] for r in A})
    ga, gb = ({c: [r for r in R if r["clip"] == c] for c in clips} for R in (A, B))
    ta, tb = summary(A)["umbral"], summary(B)["umbral"]
    rnd, D = random.Random(1), []
    for _ in range(n):
        pick = rnd.choices(clips, k=len(clips))
        D.append(f1([r for c in pick for r in gb[c]], tb)[0] - f1([r for c in pick for r in ga[c]], ta)[0])
    return f1(B, tb)[0] - f1(A, ta)[0], *np.percentile(D, [2.5, 97.5])


# ── partidos sin etiquetar ──────────────────────────────────────────
def extract(out: Path, videos: Path, per_folder: int, seed: int, skip: tuple[str, ...] = ()) -> None:
    """Clips a 1920 de ancho en momentos al azar de los partidos de `videos` (una carpeta por partido). Solo lee."""
    idx = out / "clips.json"
    have = json.loads(idx.read_text()) if idx.exists() else {}
    used = {Path(p).name for md in MatchDir.all() if (md / "ball/labels.json").exists() for p in parts(md.match.video)}
    for folder in sorted(p for p in videos.iterdir() if p.is_dir() and not p.name.startswith(skip)):
        files = [f for f in sorted(folder.iterdir()) if f.suffix.lower() in (".mp4", ".mov") and f.name not in used]
        infos = [(f, probe(f)) for f in files]                          # los del partido etiquetado no: con él se examina
        rnd = random.Random(f"{folder.name}{seed}")
        for j in range(per_folder if infos else 0):
            f, m = rnd.choices(infos, weights=[i["duration"] for _, i in infos])[0]
            t = rnd.uniform(5, max(6, m["duration"] - 5))
            cid = f"{folder.name}_{seed}_{j:03d}"
            if cid in have or shutil.disk_usage(out).free < 15e9:
                continue
            d = out / cid
            d.mkdir(exist_ok=True)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", "-y", "-threads", "2", "-ss", f"{t:.3f}", "-i", str(f),
                            "-frames:v", str(CLIP), "-vf", "scale=1920:-2", "-q:v", "3", "-start_number", "0", str(d / "%02d.jpg")],
                           capture_output=True, timeout=120)
            n = len(list(d.glob("*.jpg")))
            if n < CLIP:
                shutil.rmtree(d)
                continue
            have[cid] = {"n": n, "fps": m["fps"], "ronda": seed}
            save_json(idx, have)
    log(f"clips sin etiquetar: {len(have)}")


def auto_labels(model, width: int, root: Path, rounds: int) -> list[Sample]:
    """Posiciones que encajan en una trayectoria en movimiento; también las que el modelo dudaba o se saltó si los
    fotogramas de al lado dicen dónde tiene que estar (de esas es de las que más se aprende)."""
    clips = {k: v for k, v in json.loads((root / "clips.json").read_text()).items() if v["ronda"] <= rounds}
    S = [Sample(str(root / c), k, v["n"], None, v["fps"]) for c, v in clips.items() for k in range(v["n"])]
    C = search(model, S, width, 0.15)
    by: dict[str, list] = {}
    for s, c in zip(S, C):
        by.setdefault(s.clip, []).append(c)
    out = []
    for clip, cs in by.items():
        n, fps = len(cs), next(v["fps"] for c, v in clips.items() if clip.endswith(c))
        far = 90 * 30 / fps                                           # lo más que se mueve entre dos fotogramas
        sure: dict[int, tuple] = {}
        for j in range(1, n - 1):
            best = None
            for x, y, p in cs[j]:
                for ax, ay, ap in cs[j - 1]:
                    for bx, by_, bp in cs[j + 1]:
                        mv = np.hypot(bx - ax, by_ - ay) / 2
                        off = np.hypot(x - (ax + bx) / 2, y - (ay + by_) / 2)
                        if 1.5 < mv < far and off < 2 + 0.12 * mv and p + ap + bp >= 1.2 and (best is None or p + ap + bp - off / 10 > best[0]):
                            best = (p + ap + bp - off / 10, x, y)
            if best:
                sure[j] = best[1:]
        # hace falta un tramo de al menos 4 seguidos: algo suelto no es una trayectoria
        good, run = set(), []
        for j in range(n + 1):
            if j in sure and (not run or np.hypot(sure[j][0] - sure[run[-1]][0], sure[j][1] - sure[run[-1]][1]) < far):
                run.append(j)
            else:
                if len(run) >= 4:
                    good |= set(run)
                run = [j] if j in sure else []
        for j in range(n):
            if j in good:
                out.append(Sample(clip, j, n, sure[j], fps))
            elif j - 1 in good and j + 1 in good:
                a, b = sure[j - 1], sure[j + 1]
                out.append(Sample(clip, j, n, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), fps))
    return out


# ── la noche ────────────────────────────────────────────────────────
class Night:
    def __init__(self, root: Path, videos: Path | None, until: dt.datetime, quick: bool, per: int = 100,
                 skip: tuple[str, ...] = ()):
        self.root, self.videos, self.until, self.quick, self.per, self.skip = root, videos, until, quick, per, skip
        self.S = labelled()
        if quick:
            keep = sorted({s.clip for s in self.S})[:6]
            self.S = [s for s in self.S if s.clip in keep]
        self.results: dict[str, list[dict]] = {}
        self.cfgs: dict[str, Cfg] = {}
        log(f"{len(self.S)} fotogramas etiquetados de {len({s.clip for s in self.S})} clips; hasta {until:%d/%m %H:%M}")

    def time_left(self) -> bool:
        return dt.datetime.now() < self.until and not (self.root / "PARAR").exists()

    def half_done(self, n: int) -> bool:
        """¿Se cortó a medias la receta automática n? Se acaba aunque ya haya pasado la hora."""
        return any((self.root / "modelos").glob(f"auto{n}_*")) and not any((self.root / "examenes").glob(f"auto{n}*.json")) \
            and not (self.root / "PARAR").exists()

    def pseudo(self, cfg: Cfg, fold: int | str) -> list[Sample]:
        if not cfg.pseudo:
            return []
        f = self.root / "auto" / f"{cfg.teacher}_{cfg.pseudo}_{fold}.json"
        if not f.exists():
            f.parent.mkdir(exist_ok=True)
            t = self.cfgs[cfg.teacher]
            m = BallNet(t.channels).cuda()
            m.load_state_dict(torch.load(self.root / "modelos" / f"{t.name}_{fold}" / "modelo.pt", map_location="cuda", weights_only=True))
            P = auto_labels(m, t.width, self.root / "sin_etiquetar", cfg.pseudo)
            save_json(f, [asdict(s) for s in P])
            log(f"  etiquetas automáticas de {t.name}, grupo {fold}: {len(P)}")
        return [Sample(**{**s, "xy": tuple(s["xy"])}) for s in json.loads(f.read_text())]

    def run(self, cfg: Cfg) -> None:
        """Entrena y examina una receta en los 3 grupos."""
        self.cfgs[cfg.name] = cfg
        done = self.root / "examenes" / f"{cfg.name}.json"
        done.parent.mkdir(exist_ok=True)
        if not done.exists():
            log(f"receta {cfg.name}: {cfg}")
            R = []
            for fold in range(FOLDS):
                tr, te = split(self.S, fold)
                m = fit(cfg, tr, self.pseudo(cfg, fold), self.root / "modelos" / f"{cfg.name}_{fold}")
                r = grade(te, search(m, te, cfg.width))
                log(f"  {cfg.name} grupo {fold}: {({k: round(float(v), 3) for k, v in summary(r).items()})}")
                R += r
                del m
                torch.cuda.empty_cache()
            save_json(done, R)
        self.results[cfg.name] = json.loads(done.read_text())
        self.report()

    def in_use(self) -> None:
        """El detector que se usa ahora. Aprendió con casi todos estos clips, así que su nota sale inflada."""
        f = self.root / "examenes" / "_en_uso.json"
        f.parent.mkdir(exist_ok=True)
        if MODEL_PATH.exists() and not f.exists():
            m = load_model()
            save_json(f, grade(self.S, search(m, self.S, m.width)))
            torch.cuda.empty_cache()

    def best(self) -> str:
        return max(self.results, key=lambda k: summary(self.results[k])["f1"])

    def report(self) -> None:
        L = ["# Entrenamiento del detector de bola", "", f"Actualizado: {dt.datetime.now():%d/%m/%Y %H:%M}. Cada receta se examina con clips que no ha visto "
             f"({len(self.S)} fotogramas a mano, 3 grupos).", "",
             "| Receta | F1 | precisión | encuentra | alguna de 6 | al fondo | contra la actual (95 %) |", "|---|---|---|---|---|---|---|"]
        base = self.results.get("actual")
        for k, R in self.results.items():
            s = summary(R)
            d = "" if k == "actual" or not base else "{:+.3f} ({:+.3f} a {:+.3f})".format(*compare(base, R))
            L.append(f"| {k} | {s['f1']:.3f} | {s['precision']:.3f} | {s['recall']:.3f} | {s['alguna']:.3f} | {s['fondo']:.3f} | {d} |")
        u = self.root / "examenes" / "_en_uso.json"
        if u.exists():
            s = summary(json.loads(u.read_text()))
            L.append(f"| _en uso (ya vio estos clips: nota inflada)_ | {s['f1']:.3f} | {s['precision']:.3f} | {s['recall']:.3f} | {s['alguna']:.3f} | {s['fondo']:.3f} | |")
        c = self.root / "candidato.json"
        if c.exists():
            L += ["", f"Candidato entrenado con todo: `{json.loads(c.read_text())['receta']['name']}`."]
        L += ["", "Solo hay un partido etiquetado: mide lo bien que va en esa pista, no en todas."]
        (self.root / "informe.md").write_text("\n".join(L) + "\n")

    def final(self) -> None:
        """La mejor receta, entrenada con todas las etiquetas. Solo es candidato: no sustituye al modelo en uso."""
        cfg = self.cfgs[self.best()]
        d = self.root / "modelos" / f"{cfg.name}_todo"
        if not (d / "modelo.pt").exists():
            log(f"entrenando {cfg.name} con todas las etiquetas")
            extra = []
            if cfg.pseudo:                                             # de los tres maestros: lo que ven al menos dos
                P = [self.pseudo(cfg, f) for f in range(FOLDS)]
                seen: dict[tuple, list] = {}
                for s in (s for p in P for s in p):
                    seen.setdefault((s.clip, s.k), []).append(s)
                for v in seen.values():
                    xy = np.array([s.xy for s in v])
                    if len(v) >= 2 and np.hypot(*(xy - xy.mean(0)).T).max() < TOL:
                        extra.append(Sample(v[0].clip, v[0].k, v[0].n, tuple(map(float, xy.mean(0))), v[0].fps))
            fit(cfg, self.S, extra, d)
        shutil.copyfile(d / "modelo.pt", self.root / "candidato.tmp")
        (self.root / "candidato.tmp").replace(self.root / "candidato.pt")
        save_json(self.root / "candidato.json", {"receta": asdict(cfg), "examen": {k: float(v) for k, v in summary(self.results[cfg.name]).items()}})
        self.report()

    def go(self) -> None:
        e = 1 if self.quick else 20
        un = self.root / "sin_etiquetar"
        un.mkdir(parents=True, exist_ok=True)
        per = 2 if self.quick else self.per
        self.in_use()
        self.run(Cfg("actual", width=1280, old=True, epochs=e))
        self.run(Cfg("hd", epochs=e))
        self.final()
        if self.videos and self.time_left() and not (self.root / "auto").exists():   # con etiquetas ya sacadas, esa ronda está cerrada
            extract(un, self.videos, per, 1, self.skip)
        if not (un / "clips.json").exists():
            log("no hay partidos sin etiquetar a mano (¿disco desconectado?): se sigue solo con las etiquetas")
        teacher, n, tries = "hd", 0, 0
        while self.time_left() or self.half_done(n + 1):
            n += 1
            if (un / "clips.json").exists():
                rounds = 1 if n == 1 else 2
                if rounds == 2 and self.videos:
                    extract(un, self.videos, per, 2, self.skip)
                wide = n % 3 == 0
                cfg = Cfg(f"auto{n}" + ("_ancha" if wide else ""), channels=32 if wide else 24, epochs=e if n == 1 else e + 6 * (not self.quick),
                          pseudo=rounds, teacher=teacher, seed=n)
            else:
                cfg = Cfg(f"hd{n}", channels=(24, 32)[n % 2], epochs=e + 6, seed=n)
            self.run(cfg)
            tries += 1
            if self.best() == cfg.name:
                teacher = cfg.name
                self.final()
            if self.quick and tries == 2:
                break
        self.final()
        log("terminado; la mejor receta es", self.best())


def install(root: Path) -> None:
    cfg = json.loads((root / "candidato.json").read_text())["receta"]
    if MODEL_PATH.exists():
        shutil.copyfile(MODEL_PATH, MODEL_PATH.with_name("ball_anterior.pt"))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    save_model(torch.load(root / "candidato.pt", map_location="cpu", weights_only=True), MODEL_PATH, cfg["width"], cfg["channels"])
    log(f"instalado {cfg['name']} en {MODEL_PATH}")


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("carpeta", type=Path)
    a.add_argument("--videos", type=Path, help="partidos sin etiquetar, una carpeta por partido")
    a.add_argument("--por-partido", type=int, default=100, help="clips que se sacan de cada carpeta en cada ronda")
    a.add_argument("--sin", nargs="*", default=[], help="carpetas que no se usan (basta el principio del nombre)")
    a.add_argument("--hasta", type=dt.datetime.fromisoformat, default=dt.datetime.now() + dt.timedelta(hours=8))
    a.add_argument("--prueba", action="store_true", help="un recorrido de un par de minutos con muy pocos datos")
    a.add_argument("--instalar", action="store_true", help="no entrena: pone el candidato de CARPETA en el programa")
    a = a.parse_args()
    if a.instalar:
        return install(a.carpeta)
    a.carpeta.mkdir(parents=True, exist_ok=True)
    Night(a.carpeta, a.videos, a.hasta, a.prueba, a.por_partido, tuple(a.sin)).go()


if __name__ == "__main__":
    main()
