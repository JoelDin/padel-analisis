<div align="center">

# 🎾 Padel Recortes

**Film your padel match with one fixed camera. Get back just the points, with the score on screen and stats for every player.**
It listens for the hits, watches the players, cuts out all the ball-fetching and water breaks,
and keeps a score that corrects itself using the rules of padel.

[![web version](https://github.com/JoelDin/padel-analisis/actions/workflows/web.yml/badge.svg)](https://github.com/JoelDin/padel-analisis/actions/workflows/web.yml)
![Linux + NVIDIA](https://img.shields.io/badge/Linux%20%2B%20NVIDIA-dfe83a?labelColor=0d1b21)
![Python 3.13](https://img.shields.io/badge/python-3.13-2676d9?labelColor=0d1b21)
![Status: in development](https://img.shields.io/badge/status-in%20development-d95f1a?labelColor=0d1b21)

**English** · [Español](README.es.md)

<a href="https://joeldin.github.io/padel-analisis/"><img src="docs/demo.webp" alt="Demo with the sample match: saying who won a few points from the keyboard, the score updating, then the match chart and the stats for each pair and player" width="800"></a>

<sub>The sample match, with made-up players. The app itself is in Spanish.</sub>

</div>

**Try it right now in your browser** (nothing to install, nothing uploaded):

<p align="center">
<a href="https://joeldin.github.io/padel-analisis/"><img src="https://img.shields.io/badge/▶%20Try%20it%20in%20your%20browser-dfe83a?style=for-the-badge&labelColor=0d1b21&logo=googlechrome&logoColor=dfe83a" alt="Try it in your browser" height="44"></a>
</p>

<sub>Click <b>«Probar con un partido de ejemplo»</b> to open the sample match. The web version is for reviewing matches that are already analysed; analysing a video needs a graphics card, so that part runs in the <a href="#install">desktop app</a>.</sub>

| ✂️ Just the points | 🔢 A score that fixes itself | 📊 Stats | 🖥️ No commands |
|---|---|---|---|
| Finds every point and cuts out the rest | Uses the serve and the rules to catch mistakes | Winners, errors, smashes, serve and return, on screen and in PDF | A desktop app, plus a web version for your phone |

## What is this?

An hour and a half of padel is mostly not padel: walking, chatting, picking up balls. This turns the
full recording into a video you would actually watch again, and tells you how you played.

It is made for matches between friends, filmed with whatever camera you have behind the glass. The computer
does the long part. You do two short ones: check the few points it is unsure about, and say **who won each
point**, one key per point.

<table>
<tr>
<td><img src="docs/quien-gano.png" alt="The who won screen: the point's video, the score and the answer buttons"></td>
<td><img src="docs/resultados.png" alt="Chart with each pair's lead, point by point"></td>
</tr>
<tr>
<td align="center"><b>Who won?</b> Watch the end of the point, press a key, next</td>
<td align="center"><b>How the match went</b>: each pair's lead, point by point</td>
</tr>
</table>

## How well does it work?

Measured on matches it had never seen, which is what happens when you add a new video:

| | |
|---|---|
| 🎯 **Finds the points** | **338 of 343** (98 %), plus 6 that were not points |
| ✂️ **Cuts them in the right place** | **93 %** start within 1.5 s and end within 3 s of the real thing |
| 🤔 **Knows when it is unsure** | It asks about 1 in 10 points in the clearest match and 1 in 3 in the hardest. Of the ones it does not ask about, 95 % are fully right |
| 🔢 **Keeps the score** | Matches 99 of 100 points once you say who won each one |
| 🟡 **Sees the ball** | In 88 % of the frames where it is visible, and it is right 92 % of the times it points at it |
| 🏆 **Guesses who won a point by itself** | **57 %: not good enough yet**, so it asks you |

<details>
<summary><b>How this was measured, and where it struggles</b></summary>

- **Points:** eight matches on two courts, one labelled in full and parts of the other seven. Each was analysed
  using only what was learned from the others. The fine tuning was chosen on these same matches, so a new one may do
  slightly worse.
- **Noisy courts are harder:** 88 % of points fully right where you can hear the next court, 96 % on the quiet one.
- **Fisheye:** in a ninth match it learned nothing from, it found all 24 points, 22 fully right, with none made up.
  The player detection was improved while looking at that video, though.
- **Finding the court:** out of 27 cameras, it recognised 13 by itself, all correctly. For the rest it asks you to mark
  the court instead of making it up; this mostly happens against the light. Wide-angle support came later: of two
  such cameras, one fits perfectly and the other is up to 1 m off near the camera.
- **Score:** with half of the points unanswered, it gets 67 % right.
- **Ball:** measured on unseen clips from the only match with the ball labelled by hand. In ten other recordings it follows
  more trajectories than the previous version in almost all of them. The trained ball model is not included in this
  repository: you have to train your own.

What you correct while reviewing is used for learning, so the next matches come out better.

</details>

## Install

You need **Linux**, an **NVIDIA** graphics card, [uv](https://docs.astral.sh/uv/), `ffmpeg` and Google Chrome or
Chromium. Tested on Fedora with an RTX 4060 (8 GB) and 14 GB of RAM.

```bash
git clone https://github.com/JoelDin/padel-analisis.git
cd padel-analisis
uv sync                   # downloads several GB the first time (PyTorch)
uv run padel instalar     # adds it to your app menu
```

From then on it opens like any other program: **Padel Recortes**, in your app menu. Or run `uv run padel app`.

<sub>It takes about 6 GB, plus about 7 GB for each hour-and-a-half match. The first analysis also downloads two models (160 MB).
If you move the folder, run <code>uv run padel instalar</code> again. To update: <code>git pull && uv sync</code>.</sub>

## How to use it

1. **New match** (*Nuevo partido*): pick the video. If the camera split it into several files, select them all.
2. **Let it work.** You can close the window: it carries on in the background and tells you when it is done.
3. **Court** (*Pista*): check that the lines fall in place. If it does not recognise the court, it asks you to mark it.
4. **Match** (*Partido*): names, rules and who is who.
5. **Unsure points** (*Puntos dudosos*) and **Who won?** (*¿Quién ganó?*): answer from the keyboard.
6. **Results** (*Resultados*): build the video with the score and look at the stats.

> [!TIP]
> **For the best results:** a fixed camera, up high behind the back wall, with the whole court in view and sound on.
> 30 or 50 fps both work.

- **Your videos are never modified.** They are only read; results go in a separate folder next to the original.
- **Moved your videos?** The match tells you, and finds them again with one button.
- **Short on memory?** The analysis has a limit: if there is not enough free RAM it does not start, instead of freezing your computer.

<div align="center">
<img src="docs/estadisticas.png" alt="Game by game, and pair against pair" width="720">
</div>

<details>
<summary><b>Keyboard shortcuts for «Who won?»</b></summary>

| Key | |
|---|---|
| `A` / `B` | pair A / B won (and on to the next one) |
| `Enter` | accept the suggestion |
| `1`–`4` | who finished the point |
| `W` / `E` / `S` / `D` | winner / error / smash / double fault |
| `R` / `T` | replay the ending / the whole point |
| `Space`, `←` `→` | play or pause, frame by frame |
| `↑` `↓` | previous / next point |

</details>

<details>
<summary><b>Review a match on the web or on your phone</b></summary>

1. In the app, **Resultados → Exportar partido** (or **Preparar con vídeo**, which adds a light copy of the video, about 200 MB per hour).
2. Open the `.padel` file in the [web version](https://joeldin.github.io/padel-analisis/) and answer there. Everything stays in your browser.
3. Export it again and, back in the app, use **Importar respuestas**. It makes a backup first.

</details>

## How it works

You know a point is being played because you **hear the hits**, **see the ball** and **see the players in
position**. This does the same:

| Sense | What it picks up | What for |
|---|---|---|
| 👂 **Sound** | The "pock" of the racket | When there is play, and when each hit happens |
| 🧍 **Players** | Where each one is, in metres, and their pose | Serve formation, who serves and from which side |
| 🟡 **Ball** | Where it is in every frame | Who hits it and how the point ends (in progress) |

### The score that fixes itself

Friends lose count. The rules of padel give it away:

- **The serve changes pair every game.** If the other pair serves next, the game must have ended, and the earlier points
  are adjusted to fit.
- **The side they serve from**, right or left, says whether the points in the game add up to an even or odd number.
- **Changes of ends** can only happen at certain moments.
- **The final result**, if you know it, is used as a check.

Golden point or advantage, tie-break, super tie-break and changes of ends can all be configured.

<details>
<summary><b>The whole pipeline, step by step</b></summary>

Steps 1 to 7 run on their own (`padel/pipeline.py`) and save their progress. The rest are started from the app, and any
step can be repeated.

| # | Step | How | Code |
|---|---|---|---|
| 1 | **Prepare the video** | Metadata, mono audio at 48 kHz and a 1280 px copy, decoded and encoded on the GPU (NVDEC/NVENC). Several files in a row are treated as one match. | `ingest.py`, `video.py` |
| 2 | **Calibrate the court** | Finds the court lines and fits a camera to them, to turn pixels into metres (10 × 20 m court). Straightens wide-angle images first. If it does not fit, it saves nothing and asks you to mark the court. | `court.py` |
| 3 | **Detect the players** | YOLO11-pose in three passes per frame: the full image, the far half at ×2 and the back strip at ×3, so distant players are not lost. A homography turns their feet into metres. | `perception/players.py` |
| 4 | **Hear the hits** | Spectral flux between about 0.8 and 6 kHz, normalised (median/MAD), then peak picking. | `perception/audio_hits.py` |
| 5 | **Find the points** | One classifier decides every 0.5 s whether play is on, another whether each hit is a serve. Then the most likely split of the whole match is found at once, missed first serves are joined, and each point gets a confidence. | `events/features.py`, `events/points.py`, `events/model.py`, `events/labels.py` |
| 6 | **Who serves** | Just before the serve, the serving side is the one with a player at the net; the server's position gives the half. | `events/serve.py` |
| 7 | **Who is who** | Recognises players by the colour of their clothes (HSV histograms) and the serving rotation. You name the thumbnails once per match. | `perception/identity.py` |
| 8 | **Follow the ball** | A TrackNet-style network (small U-Net over 3 consecutive frames, 1920 px wide → heatmap). It learns from balls marked by hand and from the clear trajectories it finds itself in unlabelled matches. A tracker picks the ball in play and ignores the ones lying on the floor. | `perception/ball.py`, `perception/ball_track.py`, `scripts/entrenar_bola.py` |
| 9 | **Score** | Finds the most likely sequence of winners that respects the rules. | `scoring/engine.py`, `scoring/auto.py` |
| 10 | **Results** | A points-only video with a broadcast-style scoreboard, encoded in parallel on the GPU, plus text stats and a PDF report with charts. | `render/`, `stats.py`, `report_pdf.py` |

</details>

## What's next

- Knowing who won each point without asking. At the far end the ball is a 2 or 3 pixel blur, so this is the hard one.
- More labelled matches on different courts, especially where you can hear the next one.
- Recognising each shot (volley, *bandeja*, *víbora*, lob…) and unforced errors.
- Player history across matches.

## Development

```bash
uv run pytest                                  # tests
uv run padel analizar "path/to/match.MP4"      # analyse without the wizard
uv run padel copia                             # back up everything done by hand
uv run python web/build.py _site               # build the web version
```

The web version is the same interface and the same Python code, running inside the browser with
[Pyodide](https://pyodide.org). It is published to GitHub Pages when the app changes on `main`.

<details>
<summary><b>Project layout</b></summary>

```
padel/
  desktop.py               the desktop window
  library.py, share.py     match library; export and import
  pipeline.py              analysis queue, step by step and with a memory limit
  cli.py                   commands
  ingest.py, video.py      video preparation
  court.py                 court calibration
  perception/              sound, players, ball, who is who
  events/                  points, serve, who won
  scoring/                 padel rules and the self-correcting score
  stats.py, report_pdf.py  stats and PDF report
  render/                  video with the scoreboard
  labeling/                the interface (local server and pages)
web/                       the web version (Pyodide)
scripts/                   training and evaluation
tests/                     tests
docs/                      images for this README
data/                      processed matches (never committed)
```

</details>

Videos and everything made from them stay in `data/` and are not committed.

## Credits

Made by [JoelDin](https://github.com/JoelDin). Built with [PyTorch](https://pytorch.org),
[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), [OpenCV](https://opencv.org),
[scikit-learn](https://scikit-learn.org), [FastAPI](https://fastapi.tiangolo.com), [FFmpeg](https://ffmpeg.org) and
[Pyodide](https://pyodide.org). The ball detector follows the idea of TrackNet.

Made for people who swear that ball was in.
