# 🎾 Padel Recortes

**Graba tu partido de pádel con una cámara fija y saca un vídeo con solo los puntos, el marcador puesto y las estadísticas de cada jugador.**

[English](README.md) · **Español**

[![Probar en el navegador](https://img.shields.io/badge/Probar_en_el_navegador-1a5fb4?style=for-the-badge)](https://joeldin.github.io/padel-analisis/)
[![Versión web](https://github.com/JoelDin/padel-analisis/actions/workflows/web.yml/badge.svg)](https://github.com/JoelDin/padel-analisis/actions/workflows/web.yml)
![Python 3.13](https://img.shields.io/badge/Python-3.13-3776ab?style=for-the-badge&logo=python&logoColor=white)
![Estado: en desarrollo](https://img.shields.io/badge/estado-en_desarrollo-e5a50a?style=for-the-badge)

![Demo con el partido de ejemplo: se dice quién ganó varios puntos con el teclado y salen el marcador y las estadísticas](docs/demo.webp)

- ✂️ **Solo los puntos.** Fuera los descansos, ir a por la bola y beber agua.
- 🔢 **Marcador en el vídeo**, que se corrige solo cuando algo no cuadra con las reglas.
- 📊 **Estadísticas** por jugador y pareja: winners, errores, smashes, dobles faltas, puntos al saque y al resto. En pantalla y en PDF.
- 🖥️ **Sin comandos**: un programa con su ventana, y una versión web para revisar los partidos desde el móvil.

Está pensado para partidos entre amigos. Lo que todavía se hace a mano es decir **quién gana cada punto** (una tecla por punto) y repasar los dudosos.

## Pruébalo sin instalar nada

👉 **<https://joeldin.github.io/padel-analisis/>** → «Probar con un partido de ejemplo».

La web sirve para **revisar** partidos ya analizados: decir quién ganó cada punto y ver las estadísticas. No sube nada a
internet; todo se queda en tu navegador. **Analizar** un vídeo necesita una tarjeta gráfica y se hace con el programa.

| Cómo fue el partido | Pareja contra pareja |
|---|---|
| ![Gráfico con la ventaja de cada pareja punto a punto](docs/resultados.png) | ![Juegos y comparación entre las dos parejas](docs/estadisticas.png) |

<sub>Las capturas son del partido de ejemplo, con jugadores inventados.</sub>

## Instalar el programa

Hace falta Linux, [uv](https://docs.astral.sh/uv/), `ffmpeg`, Google Chrome (o Chromium) y una tarjeta NVIDIA. Está probado en Fedora con una RTX 4060 de 8 GB y 14 GB de RAM.

```bash
git clone https://github.com/JoelDin/padel-analisis.git
cd padel-analisis
uv sync                   # descarga varios GB la primera vez (PyTorch)
uv run padel instalar     # lo añade al menú de aplicaciones
```

Desde entonces se abre como cualquier programa: **Padel Recortes**, en el menú. También con `uv run padel app`.

Ocupa unos 6 GB, más unos 7 GB por cada partido de hora y media. El primer análisis descarga además dos modelos (160 MB).
Si mueves la carpeta, repite `uv run padel instalar`. Para actualizar: `git pull && uv sync`.

## Cómo se usa

1. **Nuevo partido**: elige el vídeo. Si la cámara lo cortó en varios, márcalos todos.
2. **Espera al análisis.** Se puede cerrar la ventana: sigue por detrás y avisa al acabar.
3. **Pista**: comprueba que las líneas caen en su sitio. Si no la reconoce, te pide marcarla.
4. **Partido**: nombres, reglas y quién es quién.
5. **Puntos dudosos** y **¿Quién ganó?**: se responden con el teclado.
6. **Resultados**: monta el vídeo con marcador y mira las estadísticas.

El resumen de cada partido dice siempre qué toca ahora.

> **Para que salga bien:** cámara fija y en alto, detrás del fondo de la pista, con toda la pista a la vista y con sonido. Funciona con vídeo de 30 o 50 fps.

- **¿Has movido los vídeos?** El partido avisa y los encuentra con un botón.
- **¿Poca memoria?** El análisis tiene un límite: si no hay RAM suficiente no empieza, en vez de colgar el ordenador.
- **Tus vídeos no se tocan.** Solo se leen; los resultados van en una carpeta aparte, al lado del original.

### Revisarlo en la web o en el móvil

1. En el programa, **Resultados → Exportar partido** (o **Preparar con vídeo**, que añade una copia ligera de unos 200 MB por hora).
2. Abre el archivo `.padel` en la web y responde ahí.
3. Expórtalo otra vez y, en el programa, usa **Importar respuestas**. Antes se hace una copia de seguridad.

### Atajos de la pestaña «¿Quién ganó?»

| Tecla | Acción |
|---|---|
| `A` / `B` | gana la pareja A / B (y pasa al siguiente) |
| `Intro` | aceptar la propuesta |
| `1`–`4` | quién terminó el punto |
| `W` / `E` / `S` / `D` | winner / error / smash / doble falta |
| `R` / `T` | ver otra vez el final / el punto entero |
| `Espacio`, `←` `→` | play / pausa, fotograma a fotograma |
| `↑` `↓` | punto anterior / siguiente |

## Qué tal funciona

| Parte | Resultado medido |
|---|---|
| **Encontrar los puntos** | 338 de 343 (98 %) en partidos que no había visto, con 6 de más |
| **Dónde empieza y acaba cada uno** | En el 93 % de los puntos está todo en su sitio: el inicio a menos de 1,5 s y el final a menos de 3 s |
| **Saber de cuáles dudar** | Pregunta por 1 de cada 10 puntos en el partido más claro y por 1 de cada 3 en los más difíciles; de los que pregunta, 1 de cada 6 tiene algo que corregir; de los demás, el 95 % está bien del todo. También pregunta si ve jugar un rato, o un saque suelto, y no ha encontrado el punto |
| **Reconocer la pista** | De 27 cámaras probadas, 13 solas y bien; en el resto no se lo inventa: pide marcarla (pasa sobre todo a contraluz, cuando la cinta de la red no se distingue del fondo). Después se añadió el gran angular: de dos cámaras así, una encaja clavada y en la otra hay hasta 1 m de error cerca de la cámara |
| **Marcador** | Cuadra en 99 de 100 puntos con los ganadores dichos a mano. Con la mitad sin responder, acierta el 67 % |
| **Ver la bola** | La encuentra en el 88 % de los fotogramas en que se ve (antes, 83 %) y acierta el 92 % de las veces que la señala, en trozos de un partido que no había visto. Solo hay un partido etiquetado para medirlo; en otras diez grabaciones sigue más trayectorias que antes en casi todas |
| **Proponer quién ganó, por la bola** | 57 %: todavía no sirve para fiarse. El detector de bola no viene incluido: hay que entrenarlo |

Los puntos se han medido con ocho partidos en dos pistas (uno etiquetado entero y trozos de los otros siete),
analizando cada uno con lo aprendido solo de los demás: es lo que pasa al meter un vídeo nuevo. En la pista más
ruidosa, donde se oye la de al lado, acierta menos (88 % del todo bien) que en la tranquila (96 %). Los ajustes
finos se eligieron con estos mismos partidos, así que en uno nuevo puede salir algo peor. En un noveno partido
grabado con ojo de pez, del que no ha aprendido nada, encontró los 24 puntos, 22 del todo bien y ninguno de más,
aunque la forma de ver a los jugadores se mejoró mirando ese vídeo.
Lo que corriges al revisar se usa para aprender, así que los siguientes partidos salen mejor.

### Lo que falta

- Saber quién gana cada punto sin preguntarlo, siguiendo la bola: al fondo ocupa 2 o 3 píxeles y sale borrosa.
- Más partidos etiquetados en pistas distintas, sobre todo donde se oye la de al lado.
- Reconocer cada golpe (volea, bandeja, víbora, globo…) y los errores no forzados.
- Historial de cada jugador entre partidos.

## ¿Cómo funciona?

Un humano sabe que se está jugando un punto porque **oye los golpes**, **ve la bola** y **ve a los jugadores
colocados**. La herramienta hace lo mismo:

| Sentido | Qué detecta | Para qué sirve |
|---|---|---|
| 👂 **Audio** | El "pock" de la pala al golpear | Cuándo hay juego y cuándo hay cada golpe |
| 🧍 **Jugadores** | Posición en metros y postura de cada uno | Formación de saque, quién saca, por qué lado |
| 🟡 **Bola** | Dónde está la bola en cada fotograma | Quién golpea, cómo acaba el punto (en desarrollo) |

### El proceso, paso a paso

El análisis hace solo los pasos 1 a 7 (`padel/pipeline.py`) y va guardando el progreso. Los demás se piden después
desde la aplicación, y cada uno se puede repetir por separado.

| # | Paso | Cómo lo hace | Código |
|---|---|---|---|
| 1 | **Preparar el vídeo** | Saca los metadatos, el audio en mono a 48 kHz y una copia reducida (1280 px de ancho) para analizar, decodificando y codificando en la GPU (NVDEC/NVENC). Varios archivos seguidos se tratan como un único partido. | `ingest.py`, `video.py` |
| 2 | **Calibrar la pista** | Busca las líneas de la pista en la imagen y ajusta una cámara que encaje con ellas, para pasar de píxeles a metros (pista de 10 × 20 m). Si el vídeo es de gran angular y las líneas salen curvas, endereza antes la imagen. Si no encaja, no guarda nada y pide marcarla en la pestaña Pista. | `court.py` |
| 3 | **Detectar jugadores** | YOLO11-pose en tres pasadas por fotograma: imagen completa para el lado cercano, la mitad lejana ampliada ×2 y la franja del fondo ampliada ×3, para no perder a los jugadores lejanos. Los pies se pasan a metros con la homografía. | `perception/players.py` |
| 4 | **Oír los golpes** | El golpe de pala es un sonido seco entre ~0,8 y 6 kHz: se calcula el *spectral flux* en esa banda, se normaliza (mediana/MAD) y se buscan picos. | `perception/audio_hits.py` |
| 5 | **Detectar los puntos** | Un clasificador decide cada 0,5 s si se está jugando y otro si cada golpe es un saque, mirando los golpes cercanos y cómo están colocados los jugadores (en proporción a cómo se mueven en ese vídeo, para que dé igual la cámara). Luego se busca el reparto de puntos más probable de todo el partido a la vez, se unen los primeros saques fallados y se calcula cuánto fiarse de cada punto. Aprende también de lo que corriges. | `events/features.py`, `events/points.py`, `events/model.py`, `events/labels.py` |
| 6 | **Quién saca** | Justo antes del saque, el lado que saca es el que tiene un jugador en la red; la posición del sacador dice desde qué mitad saca. | `events/serve.py` |
| 7 | **Quién es quién** | Reconoce a cada jugador por el color de la ropa (histogramas HSV de camiseta, mangas, pantalón y zapatillas) y por la rotación del saque. Basta con nombrar las miniaturas una vez por partido. | `perception/identity.py` |
| 8 | **Seguir la bola** | Red tipo TrackNet (U-Net pequeña sobre 3 fotogramas seguidos, a 1920 de ancho → mapa de calor). Aprende de la bola marcada a mano y de las trayectorias claras que ella misma encuentra en partidos sin marcar (`scripts/entrenar_bola.py`). Un seguimiento elige la bola del punto y descarta las que están paradas en el suelo. | `perception/ball.py`, `perception/ball_track.py` |
| 9 | **Marcador** | Busca la secuencia de ganadores más probable que respete las reglas del pádel (ver abajo). | `scoring/engine.py`, `scoring/auto.py` |
| 10 | **Resultados** | Vídeo de solo los puntos con un marcador tipo retransmisión encima (cada clip se codifica en la GPU en paralelo y luego se unen sin recodificar), estadísticas en texto e informe PDF con gráficos. | `render/`, `stats.py`, `report_pdf.py` |

### El marcador que se corrige solo

Usa las **reglas del pádel como pistas**:

- **El saque cambia de pareja cada juego.** Si en el punto siguiente saca la otra pareja, el juego tuvo que
  acabar, y se reajustan los puntos anteriores.
- **La mitad desde la que se saca** (derecha o izquierda) dice si los puntos del juego van pares o impares.
- **En partidos amateur se cuenta mal**, y lo que manda es lo que se jugó: el juego acaba cuando cambia el
  sacador.
- **El cambio de lado** solo puede pasar en momentos concretos: en juegos impares, al acabar cada set o
  nunca (configurable).
- **El resultado de los sets**, si se conoce, sirve para validar.

Reglas configurables: punto de oro o ventaja, tie-break, súper tie-break en el último set y cambio de lado.

## Para desarrollar

```bash
uv run pytest                                  # tests
uv run padel analizar "ruta/al/partido.MP4"    # analizar sin pasar por el asistente
uv run padel copia                             # copia de seguridad de lo hecho a mano
uv run python web/build.py _site               # construir la versión web
```

La web es la misma interfaz y el mismo código Python, que corre dentro del navegador con [Pyodide](https://pyodide.org). Se publica sola en GitHub Pages con cada cambio en `main`.

## Estructura

```
padel/
  desktop.py             la ventana de escritorio
  library.py, share.py   biblioteca de partidos; exportar e importar
  pipeline.py            cola del análisis, paso a paso y con la memoria limitada
  cli.py                 comandos
  ingest.py, video.py    preparación del vídeo
  court.py               calibración de la pista
  perception/            audio, jugadores, bola, quién es quién
  events/                puntos, saque, quién ganó
  scoring/               reglas del pádel y marcador que se autocorrige
  stats.py, report_pdf.py  estadísticas e informe PDF
  render/                vídeo con el marcador
  labeling/              la interfaz (servidor local y páginas)
web/                     la versión web: la misma interfaz con Python dentro del navegador (Pyodide)
tests/                   tests
docs/                    imágenes de este README
data/                    vídeos procesados (no se sube al repo)
```

Los vídeos y todo lo que se genera a partir de ellos se quedan en `data/` y no se suben al repositorio.
