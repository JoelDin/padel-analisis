"""Órdenes de `padel`. Lo normal es `padel app` (todo desde su ventana); el resto es para uso avanzado."""

import json
from pathlib import Path

import typer

from padel.config import Match, MatchDir, Rules

app = typer.Typer(no_args_is_help=True, help="Análisis automático de partidos de pádel")


@app.command()
def ingest(video: Path, video_id: str = typer.Option(..., "--id", help="nombre de la carpeta en data/"),
           team_a: str = typer.Option("A1,A2", help="jugadores de la pareja A, separados por coma"),
           team_b: str = typer.Option("B1,B2"),
           golden_point: bool = typer.Option(True, help="punto de oro (--no-golden-point = ventaja)"),
           side_change: str = typer.Option("per_set", help="odd_games | per_set | never"),
           result: str = typer.Option("", help="resultado conocido para validar, p.ej. '6-4,3-6,6-2'"),
           force: bool = False):
    """Prepara un vídeo: metadatos, audio, proxy de análisis y detección de golpes por audio."""
    from padel.ingest import ingest as run
    from padel.perception.audio_hits import detect_hits

    md = MatchDir(video_id)
    match = Match(video=str(video.resolve()),
                  teams={"A": team_a.split(","), "B": team_b.split(",")},
                  rules=Rules(golden_point=golden_point, side_change=side_change),
                  known_result=[tuple(map(int, s.split("-"))) for s in result.split(",")] if result else None)
    if (md / "match.json").exists() and force:       # rehacerlo no borra los nombres, el resultado ni los tiempos ya puestos
        match = md.match.model_copy(update={"video": match.video})
    if not (md / "match.json").exists() or force:
        md.save_match(match)
    run(md, match, force=force, progress=typer.echo)
    detect_hits(md / "audio.wav").to_parquet(md / "audio_hits.parquet")
    typer.echo(f"listo: {md.root}")


@app.command("app")
def app_(port: int = 8765, ventana: bool = typer.Option(True, help="abrir en una ventana propia (--no-ventana: solo servir)")):
    """Abre la aplicación: biblioteca de partidos, análisis, preguntas y resultados, todo sin comandos."""
    from padel.desktop import launch

    raise typer.Exit(launch(port, window=ventana))


@app.command()
def instalar():
    """Pone «Padel Recortes» en el menú de aplicaciones para abrirla con un clic."""
    from padel.desktop import install

    typer.echo(f"lista en el menú de aplicaciones ({install()})")


@app.command(hidden=True)
def paso(video_id: str, step: str, redo: bool = False):
    """Un paso del análisis (lo lanza la aplicación en un proceso aparte)."""
    from padel import pipeline

    raise typer.Exit(pipeline.run_step(MatchDir(video_id), step, redo))


@app.command()
def analizar(videos: list[Path], video_id: str = typer.Option(None, "--id", help="nombre de la carpeta en data/ "
                                                              "(por defecto, el nombre del primer vídeo)"),
             port: int = 8765, abrir: bool = typer.Option(True, help="abrir la web en el navegador")):
    """Analiza un partido de principio a fin y abre su web. Lo ya hecho no se repite.
    Si el partido está en varios archivos, pásalos todos: se tratan como un único vídeo seguido."""
    from padel import library, pipeline
    from padel.desktop import launch, running

    if running(port):
        typer.echo("la aplicación ya está abierta: usa «Nuevo partido» en su ventana", err=True)
        raise typer.Exit(1)
    lost = [str(v) for v in videos if not v.is_file()]
    if lost:
        typer.echo("no encuentro: " + ", ".join(lost), err=True)
        raise typer.Exit(1)
    videos = sorted(videos, key=lambda v: v.name)       # la cámara los numera en orden de grabación
    md = pipeline.new_match(videos, video_id or videos[0].stem)
    library.backup()                        # copia de seguridad de lo hecho a mano antes de nada
    pipeline.start(md)
    raise typer.Exit(launch(port, path=f"/m/{md.id}", window=abrir))


@app.command()
def copia(destino: Path = typer.Option(Path.home() / "padel_copias", help="carpeta donde guardar las copias")):
    """Copia de seguridad de todo lo que has hecho a mano (respuestas, quién ganó, etiquetas de puntos y de bola,
    calibraciones, datos y nombres de los partidos) en un .zip con la fecha. No copia vídeos."""
    from padel.library import backup

    r = backup(destino)
    typer.echo(f"{r['files']} archivos de {r['matches']} partidos → {r['file']}")


@app.command()
def hits(video_id: str):
    """Recalcula los golpes de audio."""
    from padel.perception.audio_hits import detect_hits

    md = MatchDir(video_id)
    h = detect_hits(md / "audio.wav")
    h.to_parquet(md / "audio_hits.parquet")
    typer.echo(f"{len(h)} candidatos a golpe")


@app.command()
def players(video_id: str, until: float = typer.Option(None, help="Analizar solo hasta este segundo")):
    """Detecta a los jugadores (pose + posición en metros) en todo el vídeo. Requiere la calibración."""
    from padel.perception.players import detect_players

    md = MatchDir(video_id)
    meta = json.loads((md / "meta.json").read_text())
    df = detect_players(md.match.video, meta, md / "court.json", md / "players.parquet", progress=typer.echo,
                        until=until)
    typer.echo(f"{len(df)} detecciones → {md / 'players.parquet'}")


@app.command()
def label(port: int = 8000):
    """Abre la app de etiquetado y calibración en http://localhost:PORT"""
    import uvicorn

    uvicorn.run("padel.labeling.app:app", host="127.0.0.1", port=port)


@app.command()
def score(video_id: str):
    """Marcador reconstruido a partir de las etiquetas, comparado con el resultado conocido."""
    from padel.labeling.app import score as compute

    md = MatchDir(video_id)
    s = compute(video_id)
    typer.echo(s.get("final") or json.dumps(s, ensure_ascii=False))
    if md.match.known_result:
        typer.echo(f"resultado real: {md.match.known_result}")


@app.command()
def stats(video_id: str, out: Path = typer.Option(None, help="fichero .txt (por defecto data/<id>/estadisticas.txt)"),
          pdf: bool = typer.Option(True, help="generar también el informe PDF"),
          set_label: str = typer.Option("Set 1", help="subtítulo del informe")):
    """Estadísticas por jugador y pareja a partir de las etiquetas."""
    from padel.stats import build_points, compute, render_txt

    md = MatchDir(video_id)
    match = md.match
    rallies = json.loads((md / "labels.json").read_text())["rallies"]
    points = build_points(rallies, match)
    title = f"Estadísticas · {'-'.join(match.teams['A'])} vs {'-'.join(match.teams['B'])} · {video_id}"
    txt = render_txt(compute(points, match), match, title)
    out = out or md / "estadisticas.txt"
    out.write_text(txt)
    typer.echo(txt)
    typer.echo(f"guardado en {out}")
    if pdf:
        from padel.report_pdf import build_pdf

        pdf_out = out.with_suffix(".pdf")
        build_pdf(compute(points, match), match, pdf_out, video_id, set_label)
        typer.echo(f"PDF en {pdf_out}")


@app.command()
def cut(video_id: str, out: Path = typer.Option(None, help="vídeo de salida (por defecto data/<id>/puntos.mp4)"),
        limit: int = typer.Option(0, help="solo los N primeros puntos (para probar)"),
        auto: bool = typer.Option(False, help="usar los puntos detectados (points.json), sin marcador")):
    """Vídeo con solo los puntos: con las etiquetas y el marcador encima, o con los detectados (--auto)."""
    from padel.render.cut import cut as run
    from padel.stats import build_points

    from padel.stats import build_points

    md = MatchDir(video_id)
    if auto:
        make_video(md, out or md / "puntos.mp4", limit)
        return
    from padel.render.cut import cut as run

    match = md.match
    out = out or md / "puntos.mp4"
    points = build_points(json.loads((md / "labels.json").read_text())["rallies"], match)
    points = points[:limit] if limit else points
    clips = run(points, match, out, json.loads((md / "meta.json").read_text())["duration"], progress=typer.echo)
    _summary(clips, out, typer.echo)


def make_video(md: MatchDir, out: Path, limit: int = 0, log=typer.echo) -> str:
    """Vídeo con los puntos detectados y las respuestas del usuario: con marcador y estadísticas si se sabe quién
    ganó todos; si no, sin marcador."""
    from padel.render.cut import cut as run
    from padel.review import apply
    from padel.scoring import auto as scoring

    match = md.match
    duration = json.loads((md / "meta.json").read_text())["duration"]
    res = scoring.score_match(md) if (md / "players.parquet").exists() else None
    if res and res["points"] and not res["missing"]:
        points = scoring.stats_points(res, match)
        points = points[:limit] if limit else points
        clips = run(points, match, out, duration, progress=log)
        write_stats(md, points, out.parent, scoring.filled_match(res, match), log)
        extra = ", con marcador y estadísticas"
    else:
        segs = apply(md)          # los detectados, con las respuestas a los puntos dudosos
        segs = segs[:limit] if limit else segs
        clips = run(None, match, out, duration, progress=log, segments=segs)
        extra = f", sin marcador (faltan {res['missing']} puntos por decir quién los ganó)" if res else ", sin marcador"
    return _summary(clips, out, log) + extra


def _summary(clips, out: Path, log) -> str:
    write_index(clips, out.with_suffix(".txt"))
    msg = f"{len(clips)} puntos, {sum(c.t1 - c.t0 for c in clips) / 60:.1f} min"
    log(f"{msg} → {out}")
    return msg


def write_stats(md: MatchDir, points, folder: Path, match=None, log=typer.echo) -> None:
    """estadisticas.txt y estadisticas.pdf del partido en `folder` (`match`: con lo reconocido ya rellenado)."""
    from padel.report_pdf import build_pdf
    from padel.stats import compute, render_txt

    match = match or md.match
    title = f"Estadísticas · {'-'.join(match.teams['A'])} vs {'-'.join(match.teams['B'])} · {md.id}"
    res = compute(points, match)
    (folder / "estadisticas.txt").write_text(render_txt(res, match, title))
    n_sets = len(points[-1].after.sets) + (0 if points[-1].after.finished else 1)
    build_pdf(res, match, folder / "estadisticas.pdf", md.id, "Partido" if n_sets > 1 else "Set 1")
    log(f"estadísticas en {folder / 'estadisticas.pdf'}")


def write_index(clips, path: Path) -> None:
    """Lista de los puntos del vídeo recortado: dónde está cada uno en el recortado y en el original."""
    fmt = lambda s: f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}" if s >= 3600 else \
        f"{int(s // 60)}:{int(s % 60):02d}"
    lines, acc = ["Punto  En el recortado  En el original  Duración"], 0.0
    for i, c in enumerate(clips):
        lines.append(f"{i + 1:4d}   {fmt(acc):>14}   {fmt(c.t0):>13}   {c.t1 - c.t0:5.0f} s")
        acc += c.t1 - c.t0
    path.write_text("\n".join(lines) + "\n")


@app.command()
def points(video_id: str):
    """Detecta automáticamente los puntos (inicio en el saque, faltas de primer saque unidas) → points.json."""
    from padel.events.model import find
    from padel.events.rallies import evaluate

    md = MatchDir(video_id)
    found = find(video_id)
    pts = found["points"]
    (md / "points.json").write_text(json.dumps(found, indent=1, default=float))
    typer.echo(f"{len(pts)} puntos → {md / 'points.json'}")
    if (md / "labels.json").exists():
        m = md.match
        R = [r for r in json.loads((md / "labels.json").read_text())["rallies"]
             if r["start"] >= m.start_time and not any(a <= r["start"] < b for a, b in m.non_scoring)]
        last = max(r["end"] for r in R) + 5
        e = evaluate([(p["start"], p["end"]) for p in pts if p["start"] < last], [(r["start"], r["end"]) for r in R])
        typer.echo(f"contra etiquetas: {e['tp']}/{e['n_true']} detectados, {e['n_pred'] - e['tp']} de más, "
                   f"inicio ±{e['start_abs_med']:.2f}s")


@app.command("ball-clips")
def ball_clips(video_id: str, n: int = 60):
    """Prepara clips de fotogramas seguidos para etiquetar la bola (se etiquetan en la app: /m/<id>/ball)."""
    from padel.perception.ball_data import make_clips

    clips = make_clips(MatchDir(video_id), n)
    if not clips:
        raise typer.BadParameter("no hay puntos de los que sacar clips: detecta antes los puntos")
    typer.echo(f"{len(clips)} clips de {clips[0]['n']} fotogramas → data/{video_id}/ball/")


@app.command("ball-points")
def ball_points(video_id: str):
    """Sigue la bola en cada punto y saca las pistas para proponer quién lo ganó (lo hecho no se repite)."""
    from padel.events import winner
    from padel.scoring.auto import score_match

    md = MatchDir(video_id)
    n = winner.track_points(md, score_match(md)["points"], log=typer.echo)
    res = score_match(md)               # calcula las pistas de los puntos nuevos
    typer.echo(f"bola seguida en {n} puntos nuevos; {len(res['points'])} puntos")


@app.command("ball-train")
def ball_train(video_ids: list[str] = typer.Argument(None, help="por defecto, todos los que tengan etiquetas de bola"),
               epochs: int = 40):
    """Entrena el detector de bola con las etiquetas de bola de los vídeos indicados → models/ball.pt"""
    from padel.perception.ball import train

    video_ids = video_ids or [m.id for m in MatchDir.all() if (m / "ball" / "labels.json").exists()]
    typer.echo(f"vídeos: {', '.join(video_ids)}")
    best = train(video_ids, epochs=epochs, log=typer.echo)
    typer.echo(f"mejor validación: {best}")


if __name__ == "__main__":
    app()
