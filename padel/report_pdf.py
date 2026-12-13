"""Informe PDF visual de un partido a partir de padel.stats.compute()."""

import io
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Flowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from padel.config import Match

FONT_DIR = "/usr/share/fonts/open-sans/"
pdfmetrics.registerFont(TTFont("OS", FONT_DIR + "OpenSans-Regular.ttf"))
pdfmetrics.registerFont(TTFont("OS-B", FONT_DIR + "OpenSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("OS-XB", FONT_DIR + "OpenSans-ExtraBold.ttf"))
for f in ("Regular", "Bold", "Semibold"):
    font_manager.fontManager.addfont(FONT_DIR + f"OpenSans-{f}.ttf")
plt.rcParams.update({"font.family": "Open Sans", "font.size": 9, "axes.edgecolor": "#c9c8c2",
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


def _legend_row(match) -> Table:
    cells = []
    for t in ("A", "B"):
        cells += [Squares([TEAM[t]]), Paragraph("-".join(match.teams[t]), ST["note"])]
    tb = Table([cells], colWidths=[5 * mm, 30 * mm, 5 * mm, 30 * mm], hAlign="LEFT")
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
        ax.set_yticks(list(y), players)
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
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.4, 1.9), sharey=True)
    for ax, (label, num, den) in zip(axes, metrics):
        y = list(range(len(players)))[::-1]
        vals = [100 * num(P[n]) / den(P[n]) if den(P[n]) else 0 for n in players]
        ax.barh(y, vals, height=0.62, color=[TEAM[team_of[n]] for n in players], edgecolor=SURFACE)
        for yi, n, v in zip(y, players, vals):
            ax.text(v + 3, yi, f"{v:.0f}%  ({num(P[n])}/{den(P[n])})", va="center", fontsize=7.5, color=INK)
        ax.set_xlim(0, 135)
        ax.set_xticks([0, 50, 100], ["0", "50%", "100%"])
        ax.set_title(label, fontsize=9.5, color=INK, loc="left", fontweight="semibold")
        ax.set_yticks(y, players)
        _style_ax(ax)
    fig.subplots_adjust(wspace=0.15)
    return _fig_to_image(fig, 180)


def _momentum(res, match) -> Image:
    """Diferencia acumulada de puntos (A − B) a lo largo del set, con las líneas de cada juego."""
    pts = [p for p in res["points"] if p.counts]
    diff, d = [0], 0
    for p in pts:
        d += 1 if p.winner == "A" else -1
        diff.append(d)
    x = list(range(len(diff)))
    fig, ax = plt.subplots(figsize=(7.4, 2.3))
    ax.fill_between(x, diff, 0, where=[v >= 0 for v in diff], color=TEAM["A"], alpha=0.18, step="post",
                    interpolate=True, linewidth=0)
    ax.fill_between(x, diff, 0, where=[v <= 0 for v in diff], color=TEAM["B"], alpha=0.18, step="post",
                    interpolate=True, linewidth=0)
    ax.step(x, diff, where="post", color=INK2, linewidth=1.6)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    # separadores y marcador de cada juego
    prev = None
    for i, p in enumerate(pts):
        key = (p.before.sets, p.before.games, p.before.tiebreak)
        if key != prev:
            ax.axvline(i, color=GRID, linewidth=0.8, zorder=0)
            lbl = "TB" if p.before.tiebreak else f"{p.before.games[0]}-{p.before.games[1]}"
            ax.text(i + 0.3, ax.get_ylim()[1] if False else max(diff) + 1.6, lbl, fontsize=6.5, color=MUTED)
            prev = key
    names = {t: "-".join(match.teams[t]) for t in ("A", "B")}
    ax.text(0.5, max(diff) + 0.2, f"{names['A']} por delante", fontsize=7.5, color=TEAM["A"], fontweight="semibold",
            va="bottom")
    ax.text(0.5, min(diff) - 0.2, f"{names['B']} por delante", fontsize=7.5, color=TEAM["B"],
            fontweight="semibold", va="top")
    ax.set_ylim(min(diff) - 2.5, max(diff) + 3)
    ax.set_xlim(0, len(diff) - 1)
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
    names = {t: "-".join(match.teams[t]) for t in ("A", "B")}
    cats = [("Winner propio", lambda t: T[t]["por_winner"], 1.0),
            ("Error del rival", lambda t: T[t]["por_no_forzado"] + T[t]["por_forzado"], 0.55),
            ("Doble falta del rival", lambda t: T[t]["por_doble_falta"], 0.28)]
    fig, ax = plt.subplots(figsize=(7.4, 1.5))
    for row, t in enumerate(("A", "B")):
        left = 0
        y = 1 - row
        for label, fn, alpha in cats:
            v = fn(t)
            ax.barh(y, v, left=left, height=0.6, color=TEAM[t], alpha=alpha, edgecolor=SURFACE, linewidth=2)
            if v:
                ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=8.5,
                        color="white" if alpha > 0.5 else INK, fontweight="semibold")
            left += v
    ax.set_yticks([1, 0], [names["A"], names["B"]])
    ax.set_xticks([])
    _style_ax(ax)
    ax.grid(False)
    # leyenda en tinta neutra (la identidad la da la intensidad, igual en ambas parejas)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=MUTED, alpha=a, label=l) for l, _, a in cats], ncol=3, frameon=False,
              loc="upper center", bbox_to_anchor=(0.45, -0.05), fontsize=8)
    return _fig_to_image(fig, 180)


def _header(match: Match, final, video_id: str, set_label: str) -> Table:
    names = {t: " / ".join(n.upper() for n in match.teams[t]) for t in ("A", "B")}
    sets = list(final.sets) + ([final.games] if final.games != (0, 0) else [])
    score_rows = [[Squares([TEAM[t]], size=3.6 * mm),
                   Paragraph(names[t], ParagraphStyle("n", fontName="OS-B", fontSize=12, textColor=colors.white))]
                  + [Paragraph(str(s[i]), ParagraphStyle("s", fontName="OS-XB", fontSize=16, alignment=1,
                                                         textColor=colors.white if s[i] > s[1 - i] else colors.HexColor("#8f99aa")))
                     for s in sets]
                  for i, t in enumerate(("A", "B"))]
    score = Table(score_rows, colWidths=[7 * mm, 68 * mm] + [12 * mm] * len(sets), rowHeights=[9 * mm, 9 * mm])
    score.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#3c4658"))]))
    d = video_id[:8]
    when = f"{d[6:8]}/{d[4:6]}/{d[:4]}" if d.isdigit() else str(date.today())
    title = [Paragraph("Estadísticas del partido", ST["h1"]),
             Paragraph(f"{set_label} · {when}", ST["sub"]), Spacer(1, 4 * mm), score]
    t = Table([[title]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(NAVY)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8 * mm), ("RIGHTPADDING", (0, 0), (-1, -1), 8 * mm),
                           ("TOPPADDING", (0, 0), (-1, -1), 6 * mm), ("BOTTOMPADDING", (0, 0), (-1, -1), 6 * mm),
                           ("ROUNDEDCORNERS", [6, 6, 6, 6])]))
    return t


def _tiles(res, match) -> Table:
    """Fila de cifras clave, una tarjeta por métrica con el valor de cada pareja."""
    T, P = res["teams"], res["players"]
    err = lambda t: sum(P[n]["errores"] for n in match.teams[t])
    win = lambda t: sum(P[n]["winner"] for n in match.teams[t])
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
    team_of = {n: t for t in ("A", "B") for n in match.teams[t]}
    names = {t: "-".join(match.teams[t]) for t in ("A", "B")}
    out = []
    top_w = max(players, key=lambda n: P[n]["winner"])
    top_e = max(players, key=lambda n: P[n]["no_forzado"] + P[n]["doble_falta"])
    top_e = max(players, key=lambda n: P[n]["errores"])
    if P[top_w]["winner"] or P[top_e]["errores"]:        # solo si se apuntó quién terminó los puntos
        out.append(f"<b>{top_w}</b> es quien más winners hace ({P[top_w]['winner']})"
                   + (f" y también quien más errores comete ({P[top_e]['errores']})."
                      if top_e == top_w else f"; <b>{top_e}</b> es quien más errores comete ({P[top_e]['errores']})."))
    for t in ("A", "B"):
        won = T[t]["puntos"]
        if won:
            gift = T[t]["por_no_forzado"] + T[t]["por_forzado"] + T[t]["por_doble_falta"]
            out.append(f"De los {won} puntos de <b>{names[t]}</b>, {gift} ({100 * gift / won:.0f}%) llegaron por "
                       f"errores del rival y {T[t]['por_winner']} por winners propios.")
    for t in ("A", "B"):
        if T[t]["bolas_break"]:
            out.append(f"<b>{names[t]}</b> convirtió {T[t]['breaks']} breaks con {T[t]['bolas_break']} bolas de break.")
    best_srv = max(players, key=lambda n: P[n]["saque_ganados"] / P[n]["saque_puntos"] if P[n]["saque_puntos"] else 0)
    s = P[best_srv]
    if s["saque_puntos"]:                                # solo si se sabe qué jugador saca
        out.append(f"Al saque, el más sólido es <b>{best_srv}</b>: su pareja gana el "
                   f"{100 * s['saque_ganados'] / s['saque_puntos']:.0f}% de los puntos que saca él.")
    best_ret = max(players, key=lambda n: P[n]["resto_ganados"] / P[n]["resto_puntos"] if P[n]["resto_puntos"] else 0)
    r = P[best_ret]
    if r["resto_puntos"]:
        out.append(f"Al resto, el más peligroso es <b>{best_ret}</b>: su pareja gana el "
                   f"{100 * r['resto_ganados'] / r['resto_puntos']:.0f}% de los puntos que resta él.")
    clutch = max(players, key=lambda n: P[n]["errores_clave"] + P[n]["doble_falta_clave"])
    c = P[clutch]["errores_clave"] + P[clutch]["doble_falta_clave"]
    if c:
        out.append(f"En bolas de juego o de break, <b>{clutch}</b> es quien más falla ({c} errores).")
    return out


def _games_table(res, match) -> Table:
    """Juego a juego: quién sacaba, cada punto como un cuadrito del color de quien lo ganó, y resultado."""
    counted = [p for p in res["points"] if p.counts]
    rows = [["Juego", "Saca", "Puntos", "Resultado"]]
    seen = []
    for p in counted:
        key = (p.before.sets, p.before.games, p.before.tiebreak)
        if key not in seen:
            seen.append(key)
    for key in seen:
        gp = [q for q in counted if (q.before.sets, q.before.games, q.before.tiebreak) == key]
        first, last = gp[0], gp[-1]
        squares = Squares([TEAM[q.winner] for q in gp])
        done = (last.after.sets, last.after.games) != (last.before.sets, last.before.games)
        if done and last.after.sets != last.before.sets:
            a, b = last.after.sets[-1]
            result = f"set {a}-{b}"
        elif done:
            result = f"{last.after.games[0]}-{last.after.games[1]}"
        else:
            result = "sin terminar"
        g = "Tie-break" if first.before.tiebreak else f"{first.before.games[0]}-{first.before.games[1]}"
        srv_team = next((t for t in ("A", "B") if first.server in match.teams[t]), first.before.server_team)
        srv = "—" if first.before.tiebreak else (first.server or "-".join(match.teams[srv_team]))
        rows.append([g, Paragraph(f'<font color="{TEAM.get(srv_team, INK)}">{srv}</font>', ST["cell"]),
                     squares, result])
    t = Table(rows, colWidths=[20 * mm, 22 * mm, CONTENT_W - 70 * mm, 28 * mm], repeatRows=1)
    t.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), "OS-B"), ("FONTNAME", (0, 1), (-1, -1), "OS"),
                           ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(INK2)),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK2)),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor(GRID)),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]))
    return t


def _full_table(res, match) -> Table:
    """Tabla completa por jugador (la vista 'tabla' de todos los gráficos)."""
    P = res["players"]
    players = [n for t in ("A", "B") for n in match.teams[t]]
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "–"
    rows = [
        ("Winners", lambda s: s["winner"]),
        ("De ellos, smash", lambda s: s["smash"]),
        ("Errores", lambda s: s["errores"]),
        ("Dobles faltas", lambda s: s["doble_falta"]),
        ("Balance (winners − errores − dobles faltas)", lambda s: s["winner"] - s["errores"] - s["doble_falta"]),
        ("Winners en bolas de juego/break", lambda s: s["winner_clave"]),
        ("Errores en bolas de juego/break", lambda s: s["errores_clave"]),
        ("Winners en puntos largos (≥15 s)", lambda s: s["winner_largo"]),
        ("Errores en puntos largos (≥15 s)", lambda s: s["no_forzado_largo"] + s["forzado_largo"]),
        ("Juegos al saque ganados", lambda s: f"{s['juegos_saque_ganados']}/{s['juegos_saque']}"),
        ("Puntos al saque ganados", lambda s: f"{pct(s['saque_ganados'], s['saque_puntos'])} ({s['saque_ganados']}/{s['saque_puntos']})"),
        ("Primeros saques dentro", lambda s: pct(s["saque_puntos"] - s["primer_fallado"], s["saque_puntos"])),
        ("Ganados con 1er saque", lambda s: pct(s["primero_ganados"], s["saque_puntos"] - s["primer_fallado"])),
        ("Ganados con 2º saque", lambda s: f"{pct(s['segundo_ganados'], s['primer_fallado'])} ({s['segundo_ganados']}/{s['primer_fallado']})"),
        ("Puntos al resto ganados", lambda s: f"{pct(s['resto_ganados'], s['resto_puntos'])} ({s['resto_ganados']}/{s['resto_puntos']})"),
        ("Ganados al resto vs 1er saque", lambda s: pct(s["resto_vs_1o_ganados"], s["resto_puntos"] - s["resto_vs_2o"])),
        ("Ganados al resto vs 2º saque", lambda s: f"{pct(s['resto_vs_2o_ganados'], s['resto_vs_2o'])} ({s['resto_vs_2o_ganados']}/{s['resto_vs_2o']})"),
    ]
    team_of = {n: t for t in ("A", "B") for n in match.teams[t]}
    head = [""] + [Paragraph(f'<font color="{TEAM[team_of[n]]}"><b>{n}</b></font>',
                             ParagraphStyle("h", fontName="OS-B", fontSize=9, alignment=1)) for n in players]
    data = [head] + [[label] + [str(fn(P[n])) for n in players] for label, fn in rows]
    t = Table(data, colWidths=[CONTENT_W - 4 * 28 * mm] + [28 * mm] * 4)
    t.setStyle(TableStyle([("FONTNAME", (0, 1), (-1, -1), "OS"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                           ("TEXTCOLOR", (0, 1), (0, -1), colors.HexColor(INK2)),
                           ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK2)),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f3ef")]),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return t


def build_pdf(res, match: Match, out, video_id: str, set_label: str = "Set 1") -> None:
    final = res["points"][-1].after
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=12 * mm,
                            bottomMargin=12 * mm, title="Estadísticas del partido",
                            author=" y ".join(", ".join(match.teams[t]) for t in ("A", "B")))
    s = [_header(match, final, video_id, set_label), Spacer(1, 5 * mm), _tiles(res, match), Spacer(1, 3 * mm)]
    s.append(Paragraph("Lo más destacado", ST["h2"]))
    s += [Paragraph(x, ST["insight"], bulletText="•") for x in _insights(res, match)]
    s.append(KeepTogether([Paragraph("Evolución del set", ST["h2"]),
                           Paragraph("Diferencia de puntos acumulada: sube cuando gana el punto la pareja azul y baja "
                                     "cuando lo gana la naranja. Las líneas verticales separan los juegos.", ST["note"]),
                           _momentum(res, match)]))
    s.append(KeepTogether([Paragraph("Cómo gana puntos cada pareja", ST["h2"]), _how_points_won(res, match)]))
    s.append(PageBreak())
    s.append(Paragraph("Cómo terminan los puntos, por jugador", ST["h2"]))
    s.append(_player_bars(res, match, [("winner", "Winners"), ("errores", "Errores"),
                                       ("doble_falta", "Dobles faltas")]))
    s.append(Paragraph("Saque", ST["h2"]))
    s.append(_pct_bars(res, match, [
        ("Primeros saques dentro", lambda p: p["saque_puntos"] - p["primer_fallado"], lambda p: p["saque_puntos"]),
        ("Puntos ganados al saque", lambda p: p["saque_ganados"], lambda p: p["saque_puntos"]),
        ("Ganados con 1er saque", lambda p: p["primero_ganados"], lambda p: p["saque_puntos"] - p["primer_fallado"]),
    ]))
    s.append(Paragraph("Resto", ST["h2"]))
    s.append(Paragraph("Con el marcador par resta el de drive; con el impar, el de revés.", ST["note"]))
    s.append(_pct_bars(res, match, [
        ("Puntos ganados al resto", lambda p: p["resto_ganados"], lambda p: p["resto_puntos"]),
        ("Ganados vs 1er saque", lambda p: p["resto_vs_1o_ganados"], lambda p: p["resto_puntos"] - p["resto_vs_2o"]),
        ("Ganados vs 2º saque", lambda p: p["resto_vs_2o_ganados"], lambda p: p["resto_vs_2o"]),
    ]))
    s.append(PageBreak())
    s.append(Paragraph("Todas las cifras por jugador", ST["h2"]))
    s.append(_full_table(res, match))
    s.append(Spacer(1, 3 * mm))
    s.append(Paragraph("Los errores (forzados y no forzados juntos) se apuntan al jugador que falla. Los smash cuentan "
                       "también como winners. Los puntos largos son los de 15 s o más. "
                       "Los puntos que sobraron por mala cuenta cuentan para winners y errores, pero no para el marcador.",
                       ST["note"]))
    s.append(PageBreak())
    s.append(Paragraph("Juego a juego", ST["h2"]))
    s.append(Paragraph("Cada cuadrito es un punto, del color de la pareja que lo ganó, en el orden en que se jugaron.",
                       ST["note"]))
    s.append(_legend_row(match))
    s.append(Spacer(1, 2 * mm))
    s.append(_games_table(res, match))
    doc.build(s)
