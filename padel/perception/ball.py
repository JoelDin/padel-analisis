"""Detector de bola tipo TrackNet: U-Net pequeña sobre 3 fotogramas seguidos → mapa de calor.

Entrada: fotogramas t-1, t, t+1, 9 canales, al ancho con el que se entrenó el modelo (va guardado en su archivo:
1920 el de scripts/entrenar_bola.py, 1280 el de «padel ball-train»). Las posiciones se dan siempre en píxeles del
proxy (1280 de ancho), como las etiquetas. La red es convolucional, así que vale para cualquier alto; para
entrenar mezclando proporciones se usa siempre una franja de TRAIN_H de alto.
Salida: mapa de calor de la bola en t (misma resolución). La bola se da por vista si el máximo
supera un umbral; su posición es el centro de masa alrededor del máximo.
"""

import hashlib
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from padel.config import MatchDir, write_atomic
from padel.video import proxy_size_of

W, H = 1280, 720          # tamaño por defecto (16:9)
TRAIN_H = 704             # alto de la franja con la que se entrena (cabe en 720 y en 960; múltiplo de 32)
SIGMA = 2.5
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "ball.pt"


# ── modelo ──────────────────────────────────────────────────────────
def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class BallNet(nn.Module):
    width = W             # ancho al que mira los fotogramas

    def __init__(self, c: int = 24):
        super().__init__()
        ch = [c, 2 * c, 4 * c, 8 * c]
        self.d0, self.d1, self.d2, self.d3 = _block(9, ch[0]), _block(ch[0], ch[1]), _block(ch[1], ch[2]), _block(ch[2], ch[3])
        self.u2, self.u1, self.u0 = _block(ch[3] + ch[2], ch[2]), _block(ch[2] + ch[1], ch[1]), _block(ch[1] + ch[0], ch[0])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        x0 = self.d0(x)
        x1 = self.d1(F.max_pool2d(x0, 2))
        x2 = self.d2(F.max_pool2d(x1, 2))
        x3 = self.d3(F.max_pool2d(x2, 2))
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        y = self.u2(up(x3, x2))
        y = self.u1(up(y, x1))
        y = self.u0(up(y, x0))
        return self.out(y)[:, 0]          # logits (B, H, W)


def to_tensor(frames: list[np.ndarray], size: tuple[int, int] | None = None) -> torch.Tensor:
    """3 fotogramas BGR → tensor (9, alto, ancho) en [0,1], reducidos a `size` (ancho, alto) si se da."""
    fr = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) if size and f.shape[1::-1] != size else f for f in frames]
    x = np.concatenate([f[:, :, ::-1] for f in fr], axis=2).astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def heatmap(xy: tuple[float, float] | None, size: tuple[int, int] = (W, H)) -> np.ndarray:
    W, H = size
    hm = np.zeros((H, W), np.float32)
    if xy is None:
        return hm
    x, y = xy
    x0, x1 = int(max(0, x - 4 * SIGMA)), int(min(W, x + 4 * SIGMA + 1))
    y0, y1 = int(max(0, y - 4 * SIGMA)), int(min(H, y + 4 * SIGMA + 1))
    gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    hm[y0:y1, x0:x1] = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * SIGMA ** 2))
    return hm


def peak(hm: np.ndarray, thr: float = 0.5) -> tuple[float, float, float] | None:
    """(x, y, score) del máximo del mapa de calor (probabilidades), o None si no llega al umbral."""
    i = int(np.argmax(hm))
    y, x = divmod(i, hm.shape[1])
    s = float(hm[y, x])
    if s < thr:
        return None
    y0, y1, x0, x1 = max(0, y - 3), y + 4, max(0, x - 3), x + 4
    w = hm[y0:y1, x0:x1]
    gy, gx = np.mgrid[y0:y0 + w.shape[0], x0:x0 + w.shape[1]]
    return float((gx * w).sum() / w.sum()), float((gy * w).sum() / w.sum()), s


# ── datos ───────────────────────────────────────────────────────────
def labeled_samples(md: MatchDir) -> list[tuple[str, int, tuple | None]]:
    """(clip, k, (x, y) | None) de cada fotograma etiquetado."""
    p = md / "ball" / "labels.json"
    if not p.exists():
        return []
    out = []
    for clip, L in json.loads(p.read_text()).items():
        for k, v in L.items():
            out.append((clip, int(k), tuple(v) if v else None))
    return out


class BallDataset(torch.utils.data.Dataset):
    def __init__(self, md: MatchDir, samples, augment: bool):
        self.dir, self.samples, self.augment = md / "ball" / "frames", samples, augment
        self.n = {c["id"]: c["n"] for c in json.loads((md / "ball" / "clips.json").read_text())}
        self.size = proxy_size_of(md)

    def _frame(self, clip: str, k: int) -> np.ndarray:
        # sin caché: cada fotograma ocupa 2,7 MB y con varios procesos de carga llenaba la RAM (13 GB)
        k = min(max(k, 0), self.n[clip] - 1)
        f = cv2.imread(str(self.dir / clip / f"{k:02d}.jpg"))
        return cv2.resize(f, self.size, interpolation=cv2.INTER_AREA)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        clip, k, xy = self.samples[i]
        frames = [self._frame(clip, k + d) for d in (-1, 0, 1)]
        w, h = self.size
        if self.augment:
            if random.random() < 0.5:
                frames = [f[:, ::-1] for f in frames]
                xy = (w - 1 - xy[0], xy[1]) if xy else None
            g = random.uniform(0.75, 1.3)
            frames = [np.clip(f.astype(np.float32) * g, 0, 255).astype(np.uint8) for f in frames]
        # franja de TRAIN_H de alto (al azar al entrenar, centrada al validar) que contenga la bola
        lo, hi = 0, h - TRAIN_H
        if xy:
            lo = min(h - TRAIN_H, max(0, int(xy[1]) + 12 - TRAIN_H))
            hi = max(lo, min(h - TRAIN_H, max(0, int(xy[1]) - 12)))
        y0 = random.randint(lo, hi) if self.augment else (lo + hi) // 2
        frames = [f[y0:y0 + TRAIN_H] for f in frames]
        xy = (xy[0], xy[1] - y0) if xy else None
        return to_tensor(frames), torch.from_numpy(heatmap(xy, (w, TRAIN_H))), torch.tensor(xy is not None)


def wbce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE con más peso en los píxeles de bola (son muy pocos)."""
    p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
    loss = -(((1 - p) ** 2) * target * torch.log(p) + (p ** 2) * (1 - target) * torch.log(1 - p))
    return loss.mean()


def evaluate(model, loader, device, thr: float = 0.5, tol: float = 6.0) -> dict:
    model.eval()
    tp = fp = fn = tn = 0
    errs = []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16):
        for x, hm, has in loader:
            pr = torch.sigmoid(model(x.to(device))).float().cpu().numpy()
            for b in range(len(pr)):
                pk = peak(pr[b], thr)
                if has[b]:
                    true = np.unravel_index(int(np.argmax(hm[b].numpy())), hm[b].shape)[::-1]
                    if pk and np.hypot(pk[0] - true[0], pk[1] - true[1]) <= tol:
                        tp += 1
                        errs.append(np.hypot(pk[0] - true[0], pk[1] - true[1]))
                    else:
                        fn += 1
                        fp += pk is not None
                else:
                    fp += pk is not None
                    tn += pk is None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "err_px": float(np.median(errs)) if errs else None}


def train(video_ids: list[str], epochs: int = 40, val_frac: float = 0.2, seed: int = 0, log=print,
          out: Path = MODEL_PATH, batch: int = 4) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if out.exists():                     # el que había no se pierde: puede ser mejor que el que salga de aquí
        shutil.copyfile(out, out.with_name(f"{out.stem}_anterior{out.suffix}"))
    tr_sets, va_sets = [], []
    for vid in video_ids:
        md = MatchDir(vid)
        S = labeled_samples(md)
        clips = sorted({c for c, _, _ in S})
        random.shuffle(clips)
        val = set(clips[:max(1, int(len(clips) * val_frac))])
        tr_sets.append(BallDataset(md, [s for s in S if s[0] not in val], True))
        va_sets.append(BallDataset(md, [s for s in S if s[0] in val], False))
    tr = torch.utils.data.ConcatDataset(tr_sets)
    va = torch.utils.data.ConcatDataset(va_sets)
    if len(tr) < batch or not len(va):
        raise ValueError(f"hay muy pocos fotogramas con la bola etiquetada ({len(tr) + len(va)}): etiqueta más clips antes de entrenar")
    log(f"entrenamiento {len(tr)} fotogramas, validación {len(va)}")
    dl = torch.utils.data.DataLoader(tr, batch_size=batch, shuffle=True, num_workers=3, drop_last=True,
                                     persistent_workers=True)
    dv = torch.utils.data.DataLoader(va, batch_size=4, num_workers=2)
    model = BallNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * len(dl))
    scaler = torch.amp.GradScaler()
    best = None
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, hm, _ in dl:
            x, hm = x.to(device, non_blocking=True), hm.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16):
                logits = model(x)
            loss = wbce(logits.float(), hm)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        m = evaluate(model, dv, device)
        f1 = 2 * m["precision"] * m["recall"] / max(m["precision"] + m["recall"], 1e-9)
        log(f"época {ep + 1:2d}  pérdida {tot / len(dl):.5f}  val: precisión {m['precision']:.3f} "
            f"recall {m['recall']:.3f}  error {m['err_px']} px")
        if best is None or f1 > best[0]:
            best = (f1, m)
            out.parent.mkdir(exist_ok=True)
            tmp = out.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(out)
    return best[1]


def save_model(state: dict, path: Path, width: int, channels: int) -> None:
    """Guarda los pesos con lo que hace falta para usarlos."""
    tmp = path.with_suffix(".tmp")
    torch.save({"model": state, "width": width, "channels": channels}, tmp)
    tmp.replace(path)


def model_tag() -> str:
    """Huella del detector instalado ("" si no hay): dice con cuál se siguió la bola en cada punto."""
    return hashlib.blake2b(MODEL_PATH.read_bytes(), digest_size=6).hexdigest() if MODEL_PATH.exists() else ""


def infer(model, x: torch.Tensor) -> torch.Tensor:
    """Mapa de calor (probabilidades) de un lote (B, 9, alto, ancho); el alto se completa a múltiplo de 32."""
    h = x.shape[-2]
    return torch.sigmoid(model(F.pad(x, (0, 0, 0, -h % 32)))).float()[:, :h]


def load_model(path: Path = MODEL_PATH, device=None) -> BallNet:
    if not Path(path).exists():
        raise FileNotFoundError(f"falta el detector de bola ({path}): etiqueta la bola en unos clips (Avanzado → Enseñar dónde está la bola) y "
                                "entrénalo con «padel ball-train». Todo lo demás funciona sin él")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        d = torch.load(path, map_location=device, weights_only=True)
        if "model" not in d:             # solo los pesos: los de siempre, a 1280
            d = {"model": d, "width": W, "channels": 24}
        m = BallNet(d["channels"]).to(device)
        m.load_state_dict(d["model"])
        m.width = d["width"]
    except Exception as e:
        raise RuntimeError(f"el detector de bola {path} está dañado o es de otra versión: hay que volver a entrenarlo") from e
    return m.eval().to(memory_format=torch.channels_last)          # algo más rápido, mismo resultado


def predict_clips(md: MatchDir, thr: float = 0.25) -> dict:
    """Candidatas del modelo para cada fotograma de los clips de etiquetado → ball/pred.json
    {clip: {k: [[x, y, score], ...]}}. La página elige entre ellas con la trayectoria de los clics
    anteriores y descarta las que no se mueven en todo el clip (bolas paradas)."""
    from padel.perception.ball_track import candidates

    model = load_model()
    device = next(model.parameters()).device
    clips = json.loads((md / "ball" / "clips.json").read_text())
    ds = BallDataset(md, [], False)
    z = model.width / ds.size[0]
    ds.size = (model.width, round(ds.size[1] * z))
    out = {}
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16):
        for c in clips:
            fr = [ds._frame(c["id"], k) for k in range(c["n"])]
            P = {}
            for k in range(c["n"]):
                x = to_tensor([fr[min(max(k + d, 0), c["n"] - 1)] for d in (-1, 0, 1)])[None].to(device)
                prob = infer(model, x)[0]
                P[k] = [[round(cx / z, 1), round(cy / z, 1), round(sc, 2)] for cx, cy, sc in candidates(prob, thr, 4)]
            out[c["id"]] = P
    write_atomic(md / "ball" / "pred.json", json.dumps(out))
    return out
