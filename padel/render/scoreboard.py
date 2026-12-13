"""Marcador estilo retransmisión: dos filas (una por pareja), sets anteriores, juegos y puntos.

    ANA / BEA                   7 | 2 | 40
    CRIS / DANI        ✶        6 | 1 | 15
"""

from functools import lru_cache
from math import cos, pi, sin

from PIL import Image, ImageDraw, ImageFont

from padel.scoring.engine import POINT_NAMES, Score

FONT = "/usr/share/fonts/julietaula-montserrat-fonts/Montserrat-Bold.otf"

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


@lru_cache
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size)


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
    """Imagen RGBA del marcador para el estado `s` (puntos del juego en curso)."""
    n_sets = len(s.sets)
    w = NAME_W + SERVE_W + n_sets * SET_W + GAME_W + PTS_W
    h = 2 * ROW_H + 1
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], fill=BG)
    d.line([0, ROW_H, w, ROW_H], fill=SEP, width=1)
    f_name, f_num = _font(24), _font(26)
    pts = point_cells(s)

    for row, team in enumerate(("A", "B")):
        y0 = row * (ROW_H + 1)
        cy = y0 + ROW_H / 2
        label = " / ".join(n.upper() for n in names[team])
        d.text((PAD, cy), label, font=f_name, fill=WHITE, anchor="lm")
        if not s.finished and s.server_team == team:
            _star(d, NAME_W + SERVE_W / 2, cy, 9)
        x = NAME_W + SERVE_W
        for sa, sb in s.sets:                      # sets terminados, en gris salvo el del ganador
            mine, theirs = (sa, sb) if team == "A" else (sb, sa)
            d.text((x + SET_W / 2, cy), str(mine), font=f_num, fill=WHITE if mine > theirs else GREY, anchor="mm")
            x += SET_W
        d.line([x, y0 + 8, x, y0 + ROW_H - 8], fill=SEP, width=1)
        d.text((x + GAME_W / 2, cy), str(s.games[row]), font=f_num, fill=WHITE, anchor="mm")
        x += GAME_W
        if not s.finished:
            d.rectangle([x, y0, x + PTS_W, y0 + ROW_H], fill=PTS_BG)
            d.text((x + PTS_W / 2, cy), pts[row], font=f_num, fill=WHITE, anchor="mm")

    if scale != 1.0:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    return img
