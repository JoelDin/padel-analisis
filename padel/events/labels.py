"""De qué se aprende a encontrar los puntos: lo etiquetado a mano (labels.json) y lo que el usuario contesta en la
aplicación sobre los puntos dudosos (review.json).

Un «sí, es un punto» solo confirma que ahí se jugó: si el usuario no movió el inicio o el final, nadie ha dicho que
estén en su sitio, y esos segundos no se usan para aprender (`start_ok`, `end_ok`).
"""

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from padel import review
from padel.config import MatchDir

DOUBT_START, DOUBT_END = (-1.0, 6.0), (-4.0, 1.5)     # s alrededor de un inicio o un final sin confirmar


@dataclass
class Labels:
    kind: str                                          # «puntos» (todo el tramo etiquetado) o «revisiones» (trozos)
    spans: list[tuple[float, float]] = field(default_factory=list)      # donde se sabe qué pasa en cada momento
    rallies: list[dict] = field(default_factory=list)

    def known(self, t: np.ndarray) -> np.ndarray:
        """Instantes de los que se sabe si se estaba jugando."""
        ok = np.zeros(len(t), bool)
        for a, b in self.spans:
            ok |= (t >= a) & (t <= b)
        for r in self.rallies:
            a, b = r["start"], r["end"]
            if not r.get("start_ok", True):
                ok &= ~((t >= a + DOUBT_START[0]) & (t <= min(a + DOUBT_START[1], b)))
            if not r.get("end_ok", True):
                ok &= ~((t >= max(b + DOUBT_END[0], a)) & (t <= b + DOUBT_END[1]))
        return ok

    def sure_starts(self) -> list[dict]:
        return [r for r in self.rallies if r.get("start_ok", True)]

    def digest(self) -> str:
        rows = [[round(float(x), 2) for x in s] for s in self.spans] + [
            [round(float(r["start"]), 2), round(float(r["end"]), 2), bool(r.get("first_serve_fault")),
             r.get("start_ok", True), r.get("end_ok", True), *([r["second"]] if r.get("second") else [])] for r in self.rallies]
        return hashlib.sha1(json.dumps(rows).encode()).hexdigest()[:12]


def from_labels(md: MatchDir) -> Labels | None:
    if not (md / "labels.json").exists():
        return None
    m = md.match
    R = [r for r in json.loads((md / "labels.json").read_text())["rallies"] if r["start"] >= m.start_time]
    if not R:
        return None
    return Labels("puntos", [(m.start_time - 2.0, max(r["end"] for r in R) + 5.0)], R)


def from_review(md: MatchDir) -> Labels | None:
    """Los trozos sobre los que el usuario ya ha contestado."""
    out = Labels("revisiones")
    for k, r in review.load(md).items():
        r = review._clean(k, r)
        if r is None or r.get("verdict") == "join":     # medio punto: ni empieza ahí ni se sabe dónde empezó
            continue
        if r.get("added"):
            if "start" not in r or "end" not in r:
                continue
            a, b = r["start"], r["end"]
        else:
            a, b = float(k), r.get("orig_end", r.get("end"))
        if b is None or b <= a:
            continue
        starts = [r.get("start", a), *r.get("splits", [])]
        ends = [*r.get("ends", []), r.get("end", b)]
        if r.get("verdict") != "no":
            if len(ends) != len(starts) or any(e <= s for s, e in zip(starts, ends)):
                continue                    # partido sin decir dónde acaba cada trozo
            last = len(starts) - 1
            out.rallies += [{"start": s, "end": e, "start_ok": i > 0 or "start" in r, "end_ok": i < last or "end" in r}
                            for i, (s, e) in enumerate(zip(starts, ends))]
        out.spans.append((min(a, starts[0]) - 0.5, max(b, ends[-1]) + 0.5))
    out.rallies.sort(key=lambda r: r["start"])
    out.spans.sort()
    return out if out.spans else None


def of(md: MatchDir) -> list[Labels]:
    """Todo lo que se sabe de un partido. Un fichero dañado no impide analizarlo: solo no se aprende de él."""
    out = []
    for read in (from_labels, from_review):
        try:
            out.append(read(md))
        except (ValueError, OSError, KeyError, TypeError, AttributeError):
            continue
    return [x for x in out if x]


def from_file(video_id: str, path) -> Labels | None:
    """Etiquetas de fuera de data/: {"<id>": {"tramos": [[a, b]], "puntos": [[inicio, fin]], "faltas": {"<inicio>": primer saque}}}."""
    d = json.loads(path.read_text()).get(video_id)
    if not d:
        return None
    first = {float(k): v for k, v in d.get("faltas", {}).items()}
    R = [{"start": first.get(a, a), "end": b, "first_serve_fault": a in first, "second": a if a in first else None} for a, b in d["puntos"]]
    return Labels("puntos", [tuple(s) for s in d["tramos"]], sorted(R, key=lambda r: r["start"]))
