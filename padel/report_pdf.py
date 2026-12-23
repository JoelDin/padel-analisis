"""Informe PDF visual de un partido a partir de padel.stats.compute()."""

import io
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Flowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from padel.config import Match

# Open Sans si está instalada (Fedora, Debian/Ubuntu, Arch); si no, la DejaVu que trae matplotlib
FONT_DIRS = ["/usr/share/fonts/open-sans", "/usr/share/fonts/truetype/open-sans", "/usr/share/fonts/TTF",
             str(Path.home() / ".local/share/fonts")]
FONTS = {"OS": "OpenSans-Regular.ttf", "OS-SB": "OpenSans-Semibold.ttf", "OS-B": "OpenSans-Bold.ttf",
         "OS-XB": "OpenSans-ExtraBold.ttf"}
DEJAVU = {"OS": "DejaVuSans.ttf"}


def _load_fonts() -> str:
    """Registra las fuentes para el PDF y los gráficos; devuelve la familia para matplotlib."""
    d = next((Path(d) for d in FONT_DIRS if all((Path(d) / f).exists() for f in FONTS.values())), None)
    bundled = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, f in FONTS.items():
        path = d / f if d else bundled / DEJAVU.get(name, "DejaVuSans-Bold.ttf")
        pdfmetrics.registerFont(TTFont(name, str(path)))
        if d:
            font_manager.fontManager.addfont(str(path))
    pdfmetrics.registerFontFamily("OS", normal="OS", bold="OS-B", italic="OS", boldItalic="OS-B")
    return "Open Sans" if d else "DejaVu Sans"


plt.rcParams.update({"font.family": _load_fonts(), "font.size": 9, "axes.edgecolor": "#c9c8c2",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})

# colores (validados para daltonismo y contraste): una por pareja
TEAM = {"A": "#2a78d6", "B": "#eb6834"}
INK, INK2, MUTED, GRID, SURFACE, NAVY = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb", "#161e2c"

W, H = A4
CONTENT_W = W - 30 * mm

ST = {
    "h1": ParagraphStyle("h1", fontName="OS-XB", fontSize=20, leading=24, textColor=colors.white),
    "sub": ParagraphStyle("sub", fontName="OS", fontSize=10, leading=13, textColor=colors.HexColor("#c3c9d4")),
    "h2": ParagraphStyle("h2", fontName="OS-B", fontSize=13, leading=16, textColor=colors.HexColor(INK),
                         spaceBefore=8, spaceAfter=4),
    "note": ParagraphStyle("note", fontName="OS", fontSize=8, leading=10.5, textColor=colors.HexColor(INK2)),
    "cell": ParagraphStyle("cell", fontName="OS", fontSize=8.5, leading=10.5, textColor=colors.HexColor(INK)),
    "insight": ParagraphStyle("insight", fontName="OS", fontSize=9.5, leading=13, textColor=colors.HexColor(INK),
                              leftIndent=8, bulletIndent=0),
}


class Squares(Flowable):
    """Fila de cuadritos de color dibujados (la fuente no tiene el carácter ■)."""

    def __init__(self, fills: list[str], size: float = 3.2 * mm, gap: float = 0.9 * mm):
        super().__init__()
        self.fills, self.size, self.gap = fills, size, gap
        self.width = len(fills) * (size + gap)
        self.height = size

    def wrap(self, *_):
        return self.width, self.height

    def draw(self):
        for i, c in enumerate(self.fills):
            self.canv.setFillColor(colors.HexColor(c))
            self.canv.roundRect(i * (self.size + self.gap), 0, self.size, self.size, 0.6, stroke=0, fill=1)


def _names(match) -> dict[str, str]:
    return {t: "-".join(match.teams[t]) for t in ("A", "B")}


def _short(name: str, n: int = 14) -> str:
    """Para los ejes de los gráficos: un nombre largo no puede comerse las barras."""
    return name if len(name) <= n else name[:n - 1].rstrip() + "…"


def _legend_row(match) -> Table:
    cells = []
    for t in ("A", "B"):
        cells += [Squares([TEAM[t]]), Paragraph(escape(_names(match)[t]), ST["note"])]
    tb = Table([cells], colWidths=[5 * mm, 60 * mm, 5 * mm, 60 * mm], hAlign="LEFT")
    tb.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    return tb


def _fig_to_image(fig, width_mm: float) -> Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=250, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    buf.seek(0)
    img = Image(buf)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width_mm * mm, width_mm * mm * ratio
    return img


def _style_ax(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _player_bars(res, match, metrics: list[tuple[str, str]], title_fmt="{}") -> Image:
    """Small multiples: un panel por métrica, una barra por jugador coloreada por pareja."""
    P = res["players"]
    players = [n for t in ("A", "B") for n in match.teams[t]]
    team_of = {n: t for t in ("A", "B") for n in match.teams[t]}
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.4, 1.9), sharey=True)
    vmax = max(max(P[n][k] for n in players) for k, _ in metrics) or 1
    for ax, (key, label) in zip(axes, metrics):
        vals = [P[n][key] for n in players]
        y = range(len(players))[::-1]
        ax.barh(list(y), vals, height=0.62, color=[TEAM[team_of[n]] for n in players], edgecolor=SURFACE,
                linewidth=1)
        for yi, v in zip(y, vals):
            ax.text(v + vmax * 0.03, yi, str(v), va="center", fontsize=8.5, color=INK, fontweight="semibold")
        ax.set_xlim(0, vmax * 1.25)
        ax.set_title(title_fmt.format(label), fontsize=9.5, color=INK, loc="left", fontweight="semibold")
        ax.set_yticks(list(y), [_short(n) for n in players])
        ax.set_xticks([])
        _style_ax(ax)
        ax.grid(False)
    fig.subplots_adjust(wspace=0.15)
    return _fig_to_image(fig, 180)


def _pct_bars(res, match, metrics) -> Image:
    """Porcentajes de saque por jugador (0-100 %), con el n debajo para no engañar con muestras pequeñas."""
    P = res["players"]
    players = [n for t in ("A", "B") for n in match.teams[t]]
    team_of = {n: t for t in ("A", "B") for n in match.teams[t]}
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.4, 1.9), sharey=True, squeeze=False)
    for ax, (label, num, den) in zip(axes[0], metrics):
        y = list(range(len(players)))[::-1]
        vals = [100 * num(P[n]) / den(P[n]) if den(P[n]) else 0 for n in players]
        ax.barh(y, vals, height=0.62, color=[TEAM[team_of[n]] for n in players], edgecolor=SURFACE)
        for yi, n, v in zip(y, players, vals):
            ax.text(v + 3, yi, f"{v:.0f}%  ({num(P[n])}/{den(P[n])})" if den(P[n]) else "–", va="center",
                    fontsize=7.5, color=INK)
        ax.set_xlim(0, 100 + 52 * len(metrics) / 3)         # que quepa «100% (44/44)» sin pisar el de al lado
        ax.set_xticks([0, 50, 100], ["0", "50%", "100%"])
        ax.set_title(label, fontsize=9.5, color=INK, loc="left", fontweight="semibold")
        ax.set_yticks(y, [_short(n) for n in players])
        _style_ax(ax)
    fig.subplots_adjust(wspace=0.15)
    return _fig_to_image(fig, 180)


def _momentum(res, match) -> Image:
    """Diferencia acumulada de puntos (A − B), con las líneas de cada juego."""
    pts = [p for p in res["points"] if p.counts]
    diff, d = [0], 0
    for p in pts:
        d += 1 if p.winner == "A" else -1
        diff.append(d)
    x = list(range(len(diff)))
    fig, ax = plt.subplots(figsize=(7.4, 1.95))
    ax.fill_between(x, diff, 0, where=[v >= 0 for v in diff], color=TEAM["A"], alpha=0.18, step="post",
                    interpolate=True, linewidth=0)
    ax.fill_between(x, diff, 0, where=[v <= 0 for v in diff], color=TEAM["B"], alpha=0.18, step="post",
                    interpolate=True, linewidth=0)
    ax.step(x, diff, where="post", color=INK2, linewidth=1.6)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    # separadores y marcador de cada juego (solo los que caben sin pisarse) y, si hay varios, de cada set
    i, last_label, last_set, gap = 0, -1e9, None, len(pts) * 0.034
    n_sets = len({g.before.sets for g in res["games"]})
    top = ax.get_xaxis_transform()
    for g in res["games"]:
        new_set = n_sets > 1 and g.before.sets != last_set
        last_set = g.before.sets
        ax.axvline(i, color=MUTED if new_set and i else GRID, linewidth=1.1 if new_set and i else 0.8, zorder=0)
        if new_set:
            ax.text(i, 1.085, f"Set {len(last_set) + 1}", transform=top, fontsize=8, color=INK, fontweight="semibold")
        if i - last_label >= gap or new_set:
            ax.text(i, 1.02, "TB" if g.tiebreak else "{}-{}".format(*g.before.games), transform=top, fontsize=6.5, color=MUTED)
            last_label = i
        i += len(g.points)
    names = _names(match)
    lo, hi = min(diff), max(diff)
    room = max(1.0, (hi - lo) * 0.16)
    box = {"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.75, "pad": 0.8}
    ax.text(0.008, 0.97, f"{names['A']} por delante", transform=ax.transAxes, fontsize=7.5, color=TEAM["A"],
            fontweight="semibold", va="top", bbox=box)
    ax.text(0.008, 0.03, f"{names['B']} por delante", transform=ax.transAxes, fontsize=7.5, color=TEAM["B"],
            fontweight="semibold", va="bottom", bbox=box)
    ax.set_ylim(lo - room, hi + room)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(0, max(1, len(diff) - 1))
    ax.set_xlabel("puntos jugados")
    ax.set_ylabel("diferencia de puntos")
    _style_ax(ax)
    ax.spines["left"].set_visible(True)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.grid(axis="x", visible=False)
    return _fig_to_image(fig, 180)


def _how_points_won(res, match) -> Image:
    """Cómo gana puntos cada pareja: barra apilada (winner propio / error NF rival / error F rival)."""
    T = res["teams"]
    names = _names(match)
    cats = [("Winner propio", lambda t: T[t]["por_winner"], 1.0),
            ("Error del rival", lambda t: T[t]["por_no_forzado"] + T[t]["por_forzado"], 0.55),
            ("Doble falta del rival", lambda t: T[t]["por_doble_falta"], 0.28)]
    if any(T[t]["por_sin_apuntar"] for t in ("A", "B")):
        cats.append(("Sin apuntar", lambda t: T[t]["por_sin_apuntar"], 0.1))
    fig, ax = plt.subplots(figsize=(7.4, 1.5))
    for row, t in enumerate(("A", "B")):
        left = 0
        y = 1 - row
        for label, fn, alpha in cats:
            v = fn(t)
            ax.barh(y, v, left=left, height=0.6, color=TEAM[t], alpha=alpha, edgecolor=SURFACE, linewidth=2)
            if v >= 0.012 * max(T["A"]["puntos"], T["B"]["puntos"]):
                ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=8.5,
                        color="white" if alpha > 0.6 else INK, fontweight="semibold")
            left += v
    ax.set_yticks([1, 0], [_short(names["A"], 24), _short(names["B"], 24)])
    ax.set_xticks([])
    _style_ax(ax)
    ax.grid(False)
    # leyenda en tinta neutra (la identidad la da la intensidad, igual en ambas parejas)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=MUTED, alpha=a, label=l) for l, _, a in cats], ncol=4, frameon=False,
              loc="upper center", bbox_to_anchor=(0.45, -0.05), fontsize=8)
    return _fig_to_image(fig, 180)


def _header(match: Match, final, video_id: str, set_label: str) -> Table:
    names = {t: escape(" / ".join(n.upper() for n in match.teams[t])) for t in ("A", "B")}
    sets = list(final.sets) + ([final.games] if final.games != (0, 0) or not final.sets else [])
    name_w = min(68 * mm + max(0, max(len(n) for n in names.values()) - 28) * 2.4 * mm, 100 * mm)
    size = min(12.0, 12.0 * (name_w - 12) / max(stringWidth(n, "OS-B", 12) for n in names.values()))    # en una línea
    score_rows = [[Squares([TEAM[t]], size=3.6 * mm),
                   Paragraph(names[t], ParagraphStyle("n", fontName="OS-B", fontSize=size, textColor=colors.white))]
                  + [Paragraph(str(s[i]), ParagraphStyle("s", fontName="OS-XB", fontSize=16, alignment=1,
                                                         textColor=colors.white if s[i] > s[1 - i] else colors.HexColor("#8f99aa")))
                     for s in sets]
                  for i, t in enumerate(("A", "B"))]
    score = Table(score_rows, colWidths=[7 * mm, name_w] + [12 * mm] * len(sets), rowHeights=[9 * mm, 9 * mm], hAlign="LEFT")
    score.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#3c4658"))]))
    d = video_id[:8]
    when = f"{d[6:8]}/{d[4:6]}/{d[:4]}" if len(d) == 8 and d.isdigit() else escape(video_id)     # el nombre del partido
    title = [Paragraph("Estadísticas del partido", ST["h1"]),
             Paragraph(f"{set_label} · {when}", ST["sub"]), Spacer(1, 4 * mm), score]
    t = Table([[title]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(NAVY)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8 * mm), ("RIGHTPADDING", (0, 0), (-1, -1), 8 * mm),
                           ("TOPPADDING", (0, 0), (-1, -1), 6 * mm), ("BOTTOMPADDING", (0, 0), (-1, -1), 6 * mm),
                           ("ROUNDEDCORNERS", [6, 6, 6, 6])]))
    return t


def _noted(res) -> bool:
    """¿Se apuntó de algún punto quién lo terminó?"""
    return any(p.by in res["players"] for p in res["points"])


def _tiles(res, match) -> Table:
    """Fila de cifras clave, una tarjeta por métrica con el valor de cada pareja."""
    T, P = res["teams"], res["players"]
    noted = _noted(res)
    err = lambda t: sum(P[n]["errores"] for n in match.teams[t]) if noted else "·"
    win = lambda t: sum(P[n]["winner"] for n in match.teams[t]) if noted else "·"
    items = [("Puntos ganados", T["A"]["puntos"], T["B"]["puntos"]),
             ("Winners", win("A"), win("B")),
             ("Errores", err("A"), err("B")),
             ("Breaks", T["A"]["breaks"], T["B"]["breaks"]),
             ("Puntos en el tie-break", T["A"]["tb_puntos"], T["B"]["tb_puntos"])]
    lab = ParagraphStyle("l", fontName="OS", fontSize=7.5, leading=9, textColor=colors.HexColor(INK2), alignment=1)
    cells = []
    for label, a, b in items:
        cells.append([Paragraph(label, lab),
                      Paragraph(f'<font color="{TEAM["A"]}">{a}</font> <font size="11" color="{MUTED}">–</font> '
                                f'<font color="{TEAM["B"]}">{b}</font>',
                                ParagraphStyle("v", fontName="OS-XB", fontSize=17, leading=21, alignment=1))])
    w = CONTENT_W / len(items)
    t = Table([cells], colWidths=[w] * len(items))
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(GRID)),
                           ("INNERGRID", (0, 0), (-1, -1), 0.6, colors.HexColor(GRID)),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 4 * mm), ("BOTTOMPADDING", (0, 0), (-1, -1), 4 * mm)]))
    return t


def _insights(res, match) -> list[str]:
    """Frases automáticas con lo más destacado (se calculan, no se escriben a mano)."""
    P, T = res["players"], res["teams"]
    players = [n for t in ("A", "B") for n in match.teams[t]]
    names = {t: escape(n) for t, n in _names(match).items()}
    out = []
    top_w = max(players, key=lambda n: P[n]["winner"])
    top_e = max(players, key=lambda n: P[n]["errores"])
    if P[top_w]["winner"] or P[top_e]["errores"]:        # solo si se apuntó quién terminó los puntos
        win = f"es quien más winners hace ({P[top_w]['winner']})" if P[top_w]["winner"] else ""
        err = f"quien más errores comete ({P[top_e]['errores']})" if P[top_e]["errores"] else ""
        if win and err:
            err = f" y también {err}" if top_e == top_w else f"; <b>{escape(top_e)}</b> es {err}"
        out.append(f"<b>{escape(top_w)}</b> {win}{err}." if win else f"<b>{escape(top_e)}</b> es {err}.")
    for t in ("A", "B"):
        won = T[t]["puntos"] - T[t]["por_sin_apuntar"]       # los puntos de los que se sabe cómo acabaron
        if won:
            gift = T[t]["por_no_forzado"] + T[t]["por_forzado"] + T[t]["por_doble_falta"]
            how = "puntos" if won == T[t]["puntos"] else "puntos con el final apuntado"
            out.append(f"De los {won} {how} de <b>{names[t]}</b>, {gift} ({100 * gift / won:.0f}%) llegaron por "
                       f"errores del rival y {T[t]['por_winner']} por winners propios.")
    for t in ("A", "B"):
        if T[t]["bolas_break"]:
            b, bp = T[t]["breaks"], T[t]["bolas_break"]
            out.append(f"<b>{names[t]}</b> hizo {b} break{'s' * (b != 1)} con {bp} bola{'s' * (bp != 1)} de break.")
    best_srv = max(players, key=lambda n: P[n]["saque_ganados"] / P[n]["saque_puntos"] if P[n]["saque_puntos"] else 0)
    s = P[best_srv]
    if s["saque_puntos"]:                                # solo si se sabe qué jugador saca
        out.append(f"Al saque, el más sólido es <b>{escape(best_srv)}</b>: su pareja gana el "
                   f"{100 * s['saque_ganados'] / s['saque_puntos']:.0f}% de los puntos que saca él.")
    best_ret = max(players, key=lambda n: P[n]["resto_ganados"] / P[n]["resto_puntos"] if P[n]["resto_puntos"] else 0)
    r = P[best_ret]
    if r["resto_puntos"]:
        out.append(f"Al resto, el más peligroso es <b>{escape(best_ret)}</b>: su pareja gana el "
                   f"{100 * r['resto_ganados'] / r['resto_puntos']:.0f}% de los puntos que resta él.")
    clutch = max(players, key=lambda n: P[n]["errores_clave"] + P[n]["doble_falta_clave"])
    c = P[clutch]["errores_clave"] + P[clutch]["doble_falta_clave"]
    if c:
        out.append(f"En bolas de juego o de break, <b>{escape(clutch)}</b> es quien más falla ({c} error{'es' * (c != 1)}).")
    return out


def _games_table(res, match) -> Table:
    """Juego a juego: quién sacaba, cada punto como un cuadrito del color de quien lo ganó, y resultado."""
    rows, heads = [["Juego", "Saca", "Puntos", "Resultado"]], []
    n_sets, prev = len({g.before.sets for g in res["games"]}), None
    width = CONTENT_W - 82 * mm
    for g in res["games"]:
        if n_sets > 1 and g.before.sets != prev:
            prev = g.before.sets
            heads.append(len(rows))
            rows.append([f"Set {len(prev) + 1}", "", "", ""])
        server = g.points[0].server
        srv_team = next((t for t in ("A", "B") if server in match.teams[t]), g.before.server_team)
        srv = "—" if g.tiebreak else escape(server or _names(match)[srv_team])
        size = min(3.2 * mm, width / len(g.points) - 0.9 * mm)      # un juego muy largo también cabe en una línea
        rows.append(["Tie-break" if g.tiebreak else "{}-{}".format(*g.before.games),
                     Paragraph(f'<font color="{TEAM[srv_team]}">{srv}</font>', ST["cell"]),
                     Squares([TEAM[q.winner] for q in g.points], size=size), g.result])
    t = Table(rows, colWidths=[20 * mm, 32 * mm, CONTENT_W - 80 * mm, 28 * mm], repeatRows=1)
    t.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), "OS-B"), ("FONTNAME", (0, 1), (-1, -1), "OS"),
                           ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(INK2)),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK2)),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor(GRID)),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
                           *(("FONTNAME", (0, i), (0, i), "OS-B") for i in heads),
                           *(("TOPPADDING", (0, i), (0, i), 6) for i in heads)]))
    return t


def _faults(res) -> bool:
    """¿Se sabe de algún punto si entró el primer saque?"""
    return any(p.first_fault is not None for p in res["points"])


def _full_table(res, match) -> Table:
    """Tabla completa por jugador (la vista 'tabla' de todos los gráficos)."""
    P = res["players"]
    players = [n for t in ("A", "B") for n in match.teams[t]]
    pct = lambda a, b: f"{100 * a / b:.0f}% ({a}/{b})" if b else "–"
    faults = _faults(res)
    rows = [] if not _noted(res) else [
        ("Winners", lambda s: s["winner"]),
        ("De ellos, smash", lambda s: s["smash"]),
        ("Errores", lambda s: s["errores"]),
        ("Dobles faltas", lambda s: s["doble_falta"]),
        ("Balance (winners − errores − dobles faltas)", lambda s: s["winner"] - s["errores"] - s["doble_falta"]),
        ("Winners en bolas de juego/break", lambda s: s["winner_clave"]),
        ("Errores en bolas de juego/break", lambda s: s["errores_clave"]),
        ("Winners en puntos largos (≥15 s)", lambda s: s["winner_largo"]),
        ("Errores en puntos largos (≥15 s)", lambda s: s["no_forzado_largo"] + s["forzado_largo"]),
    ]
    rows += [
        ("Juegos al saque ganados", lambda s: f"{s['juegos_saque_ganados']}/{s['juegos_saque']}"),
        ("Puntos al saque ganados", lambda s: pct(s["saque_ganados"], s["saque_puntos"])),
        *([("Primeros saques dentro", lambda s: pct(s["saque_visto"] - s["primer_fallado"], s["saque_visto"])),
           ("Ganados con 1er saque", lambda s: pct(s["primero_ganados"], s["saque_visto"] - s["primer_fallado"])),
           ("Ganados con 2º saque", lambda s: pct(s["segundo_ganados"], s["primer_fallado"]))] if faults else []),
        ("Puntos al resto ganados", lambda s: pct(s["resto_ganados"], s["resto_puntos"])),
        *([("Ganados al resto vs 1er saque", lambda s: pct(s["resto_vs_1o_ganados"], s["resto_vs_1o"])),
           ("Ganados al resto vs 2º saque", lambda s: pct(s["resto_vs_2o_ganados"], s["resto_vs_2o"]))] if faults else []),
    ]
    team_of = {n: t for t in ("A", "B") for n in match.teams[t]}
    head = [""] + [Paragraph(f'<font color="{TEAM[team_of[n]]}"><b>{escape(n)}</b></font>',
                             ParagraphStyle("h", fontName="OS-B", fontSize=9, alignment=1)) for n in players]
    data = [head] + [[label] + [str(fn(P[n])) for n in players] for label, fn in rows]
    t = Table(data, colWidths=[CONTENT_W - len(players) * 28 * mm] + [28 * mm] * len(players))
    t.setStyle(TableStyle([("FONTNAME", (0, 1), (-1, -1), "OS"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                           ("TEXTCOLOR", (0, 1), (0, -1), colors.HexColor(INK2)),
                           ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK2)),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f3ef")]),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return t


def build_pdf(res, match: Match, out, video_id: str, set_label: str = "Set 1") -> None:
    """`video_id`: el del partido (empieza por la fecha) o el nombre que se quiera poner en la cabecera."""
    if not res["points"]:
        raise ValueError("aún no hay ningún punto con ganador: no se pueden sacar las estadísticas")
    match = res["match"]
    P, points = res["players"], res["points"]
    ended = any(p.end_type for p in points)              # si no se apuntó cómo acaban, no hay gráficos de eso
    noted = _noted(res)
    serving, returning, faults = any(c["saque_puntos"] for c in P.values()), any(c["resto_puntos"] for c in P.values()), _faults(res)
    several = len({len(p.before.sets) for p in points}) > 1
    tmp = Path(out).with_name(f".{Path(out).name}.tmp")  # a medias no pisa el informe de antes
    doc = SimpleDocTemplate(str(tmp), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=12 * mm,
                            bottomMargin=12 * mm, title="Estadísticas del partido",
                            author=" y ".join(", ".join(match.teams[t]) for t in ("A", "B")))
    s = [_header(match, points[-1].after, video_id, set_label), Spacer(1, 5 * mm), _tiles(res, match), Spacer(1, 3 * mm)]
    insights = _insights(res, match)
    if insights:
        s.append(Paragraph("Lo más destacado", ST["h2"]))
        s += [Paragraph(x, ST["insight"], bulletText="•") for x in insights]
    s.append(KeepTogether([Paragraph("Evolución del partido" if several else "Evolución del set", ST["h2"]),
                           Paragraph("Diferencia de puntos acumulada: sube cuando gana el punto la pareja azul y baja "
                                     "cuando lo gana la naranja. Las líneas verticales separan los juegos.", ST["note"]),
                           _momentum(res, match)]))
    if ended:
        s.append(KeepTogether([Paragraph("Cómo gana puntos cada pareja", ST["h2"]), _how_points_won(res, match)]))
    page = []
    if noted:
        page.append(Paragraph("Cómo terminan los puntos, por jugador", ST["h2"]))
        page.append(_player_bars(res, match, [("winner", "Winners"), ("errores", "Errores"),
                                              ("doble_falta", "Dobles faltas")]))
    else:
        page.append(Paragraph("No se ha apuntado quién termina los puntos ni cómo: si lo dices en «¿Quién ganó?», aquí "
                              "salen los winners y los errores de cada jugador.", ST["note"]))
    won = ("Puntos ganados al saque", lambda p: p["saque_ganados"], lambda p: p["saque_puntos"])
    if serving:
        page.append(Paragraph("Saque", ST["h2"]))
        page.append(_pct_bars(res, match, [
            ("Primeros saques dentro", lambda p: p["saque_visto"] - p["primer_fallado"], lambda p: p["saque_visto"]),
            won,
            ("Ganados con 1er saque", lambda p: p["primero_ganados"], lambda p: p["saque_visto"] - p["primer_fallado"]),
        ] if faults else [won]))
    won = ("Puntos ganados al resto", lambda p: p["resto_ganados"], lambda p: p["resto_puntos"])
    if returning:
        page.append(Paragraph("Resto", ST["h2"]))
        page.append(Paragraph("Con el marcador par resta el de drive; con el impar, el de revés.", ST["note"]))
        page.append(_pct_bars(res, match, [
            won,
            ("Ganados vs 1er saque", lambda p: p["resto_vs_1o_ganados"], lambda p: p["resto_vs_1o"]),
            ("Ganados vs 2º saque", lambda p: p["resto_vs_2o_ganados"], lambda p: p["resto_vs_2o"]),
        ] if faults else [won]))
    # página nueva, salvo que lo anterior ya haya saltado a una casi vacía
    s += [CondPageBreak(H * 0.62), *page]
    s.append(PageBreak())
    s.append(Paragraph("Todas las cifras por jugador", ST["h2"]))
    s.append(_full_table(res, match))
    s.append(Spacer(1, 3 * mm))
    if noted:
        s.append(Paragraph("Los errores (forzados y no forzados juntos) se apuntan al jugador que falla. Los smash cuentan "
                           "también como winners. Los puntos largos son los de 15 s o más. Los puntos que sobraron por "
                           "mala cuenta cuentan para winners y errores, pero no para el marcador.", ST["note"]))
    s.append(PageBreak())
    s.append(Paragraph("Juego a juego", ST["h2"]))
    s.append(Paragraph("Cada cuadrito es un punto, del color de la pareja que lo ganó, en el orden en que se jugaron.",
                       ST["note"]))
    s.append(_legend_row(match))
    s.append(Spacer(1, 2 * mm))
    s.append(_games_table(res, match))
    try:
        doc.build(s)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
