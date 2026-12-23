"""Marcador estilo retransmisión: dos filas (una por pareja), sets anteriores, juegos y puntos.

    ANA / BEA                   7 | 2 | 40
    CRIS / DANI        ✶        6 | 1 | 15
"""

from functools import lru_cache
from math import cos, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from padel.scoring.engine import POINT_NAMES, Score

# Montserrat si está instalada (Fedora, Debian/Ubuntu, a mano); si no, la DejaVu Sans Bold que trae matplotlib
FONTS = ["/usr/share/fonts/julietaula-montserrat-fonts/Montserrat-Bold.otf",
         "/usr/share/fonts/opentype/montserrat/Montserrat-Bold.otf",
         "/usr/share/fonts/truetype/montserrat/Montserrat-Bold.ttf",
         "/usr/share/fonts/open-sans/OpenSans-Bold.ttf"]

ROW_H = 46
NAME_W = 330
SERVE_W = 34
SET_W = 40
GAME_W = 46
PTS_W = 64
PAD = 16

BG = (22, 30, 44, 235)          # azul muy oscuro
SEP = (60, 72, 92, 255)
PTS_BG = (52, 64, 84, 245)
WHITE = (245, 247, 250, 255)
GREY = (150, 160, 175, 255)


@lru_cache(maxsize=1)
def _font_path() -> str:
    home = Path.home() / ".local/share/fonts"
    found = next((f for f in FONTS if Path(f).exists()), None) or next(map(str, home.rglob("Montserrat-Bold.*tf")), None)
    if found:
        return found
    import matplotlib

    return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")


@lru_cache
def _font(size: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(_font_path(), size)


def _fit(names: dict[str, list[str]], width: float, size: float) -> tuple[dict[str, str], ImageFont.FreeTypeFont]:
    """Los nombres de las dos parejas con la misma letra, sin salirse: primero más pequeña y, si no basta, recortados."""
    label = lambda cut: {t: " / ".join(n if len(n) <= cut else n[:cut - 1].rstrip() + "…" for n in
                                       (str(x).upper() for x in names[t])) for t in ("A", "B")}
    longest = max(len(str(n)) for t in ("A", "B") for n in names[t] or [""])
    f = _font(size)
    for cut in range(max(longest, 1), 0, -1):
        labels = label(cut)
        w = max(_font(size).getlength(x) for x in labels.values())
        if w <= width:
            return labels, _font(size)
        if w * 0.68 <= width:
            return labels, _font(int(size * width / w * 4) / 4)
    return labels, f


def _star(d: ImageDraw.ImageDraw, cx: float, cy: float, r: float) -> None:
    """Estrella de 6 puntas (indica la pareja que saca)."""
    pts = []
    for k in range(12):
        rad = r if k % 2 == 0 else r * 0.45
        a = -pi / 2 + k * pi / 6
        pts.append((cx + rad * cos(a), cy + rad * sin(a)))
    d.polygon(pts, fill=WHITE)


def point_cells(s: Score) -> tuple[str, str]:
    a, b = s.points
    if s.tiebreak:
        return str(a), str(b)
    if a >= 3 and b >= 3:
        if a == b:
            return "40", "40"
        return ("AD", "40") if a > b else ("40", "AD")
    return POINT_NAMES[min(a, 3)], POINT_NAMES[min(b, 3)]


def render(s: Score, names: dict[str, list[str]], scale: float = 1.0) -> Image.Image:
    """Imagen RGBA del marcador para el estado `s` (puntos del juego en curso). `scale` 1 es para 1080p."""
    k = scale
    row_h, name_w, serve_w, set_w, game_w, pts_w, pad = (max(1, round(v * k)) for v in
                                                         (ROW_H, NAME_W, SERVE_W, SET_W, GAME_W, PTS_W, PAD))
    line = max(1, round(k))
    w = name_w + serve_w + len(s.sets) * set_w + game_w + pts_w
    h = 2 * row_h + line
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], fill=BG)
    d.rectangle([0, row_h, w, row_h + line - 1], fill=SEP)
    labels, f_name = _fit(names, name_w - pad - 6 * k, 24 * k)
    f_num = _font(26 * k)
    pts = point_cells(s)

    for row, team in enumerate(("A", "B")):
        y0 = row * (row_h + line)
        cy = y0 + row_h / 2
        d.text((pad, cy), labels[team], font=f_name, fill=WHITE, anchor="lm")
        if not s.finished and s.server_team == team:
            _star(d, name_w + serve_w / 2, cy, 9 * k)
        x = name_w + serve_w
        for sa, sb in s.sets:                      # sets terminados, en gris salvo el del ganador
            mine, theirs = (sa, sb) if team == "A" else (sb, sa)
            d.text((x + set_w / 2, cy), str(mine), font=f_num, fill=WHITE if mine > theirs else GREY, anchor="mm")
            x += set_w
        if s.finished:                             # ya no hay juego en curso: solo los sets
            continue
        d.rectangle([x, y0 + round(8 * k), x + line - 1, y0 + row_h - round(8 * k)], fill=SEP)
        d.text((x + game_w / 2, cy), str(s.games[row]), font=f_num, fill=WHITE, anchor="mm")
        x += game_w
        d.rectangle([x, y0, x + pts_w, y0 + row_h], fill=PTS_BG)
        d.text((x + pts_w / 2, cy), pts[row], font=f_num, fill=WHITE, anchor="mm")
    if s.finished:
        img = img.crop((0, 0, w - game_w - pts_w + pad, h))
    return img
