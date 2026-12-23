# 🎾 Padel Recortes

> 🚧 **En desarrollo.** Ya se puede usar para recortar partidos y sacar el marcador y las estadísticas, pero
> todavía necesita ayuda a mano: decir quién gana cada punto y revisar los puntos dudosos.

**Dos formas de usarlo:**

- 🖥️ **Programa para el ordenador** (Linux + NVIDIA): lo hace todo, desde el vídeo de la cámara hasta el resultado final.
- 🌐 **Versión web**, en <https://joeldin.github.io/padel-analisis/>: para revisar un partido ya analizado desde
  cualquier sitio (también el móvil), decir quién ganó cada punto y ver las estadísticas. Trae un partido de ejemplo.
  No sube nada: todo se queda en el navegador.

Herramienta que analiza el vídeo de un partido de pádel grabado con una cámara fija (elevada, detrás del
fondo de la pista) y saca:

1. **Un vídeo con solo los puntos.** Fuera los descansos, el ir a buscar la bola, beber agua…
2. **El marcador** de cada punto, juego y set, que se corrige solo cuando algo no cuadra.
3. **Las estadísticas de cada jugador y pareja**: winners, errores, smashes, dobles faltas, puntos al saque y al resto…

Está pensada para partidos amateur entre amigos. La idea es acabar haciendo lo mínimo posible a mano.

---

## Qué está hecho y qué falta

### ✅ Funciona

| Parte | Qué hace | Qué tal va |
|---|---|---|
| **Preparar el vídeo** | Audio, golpes por sonido y una versión reducida para analizar (NVDEC). Admite varios archivos seguidos como un solo partido | Vídeos 16:9 y 4:3, a 30 o 50 fps |
| **Calibrar la pista** | Encuentra sola las líneas y comprueba que encajan con la imagen; si no está segura, no se lo inventa y pide marcar las esquinas | De 27 cámaras probadas, 13 solas y bien; el resto, a mano |
| **Detectar jugadores** | Pose (YOLO11) y posición en metros, con recortes ampliados del fondo para los jugadores lejanos | Casi siempre ve a los 4 |
| **Recortar los puntos** | Un clasificador (audio + jugadores) decide cuándo se juega; cada punto empieza en el saque; los primeros saques fallados se unen al punto | En el partido etiquetado: 101 de 101 puntos, 1 de más; inicio ±0,12 s |
| **Puntos dudosos** | La web pregunta solo por los raros (muy cortos, muy largos, sin saque claro) | — |
| **Marcador** | Busca la secuencia de marcadores más coherente con todo: lado y mitad del saque, cambios de sacador, cambios de lado y resultado final de los sets | Con los ganadores dichos a mano, cuadra en 100 de 101 puntos |
| **«¿Quién ganó?»** | Pestaña para decir quién gana cada punto con el teclado (y, si quieres, quién lo terminó y cómo: winner, error, smash o doble falta) | Unos segundos por punto |
| **Quién es quién** | Reconoce a cada jugador por la ropa y por la rotación del saque: quién saca cada punto y quién juega de derecha, sin rellenarlo | Las miniaturas se nombran una sola vez por partido |
| **Resultado final** | Vídeo con el marcador encima, `estadisticas.txt` y un informe PDF con gráficos, en una carpeta junto al vídeo original | — |
| **Aplicación** | Biblioteca de partidos, asistente para añadir vídeos, análisis con progreso y cancelar, calibración, puntos dudosos, ¿Quién ganó?, estadísticas con gráficos | Ventana propia en el ordenador, y versión web para revisar |

### 🔨 A medias

- **Seguimiento de la bola.** Hay un detector entrenado con fotogramas etiquetados y un seguimiento que
  elige la bola del punto (no las que hay paradas por el suelo). Funciona, pero la bola al fondo de la pista
  ocupa 2–3 píxeles y a 30 fps sale borrosa.
- **Proponer quién ganó cada punto.** Usa la bola para proponerlo y en la web se acepta con `Intro`, pero
  acierta solo un 57 % de los puntos. Hoy lo fiable sigue siendo decirlo a mano.
- **Final de cada punto.** El inicio se corta muy bien, pero el final a veces se va más de 1 s, tarde o pronto.

### ⏳ Falta

- **Analizar la bola a más resolución** con vídeos de 2.7K a 50 fps y volver a entrenarla con ellos.
- **Saber quién gana cada punto sin preguntarlo**, a partir de la bola: bote, red, fuera, doble bote.
- **Cortar el final del punto cuando la bola muere**, y no solo por el último golpe oído.
- **Aprender de las correcciones** hechas en la web, para que el recorte mejore con el uso.
- **Probar el recorte en más pistas**: de momento solo se ha entrenado con un partido etiquetado.
- **Tipo de cada golpe**: volea, bandeja, víbora, remate, bajada de pared, globo; y derecha o revés por golpe.
- **Errores forzados y no forzados** detectados solos.
- **Perfiles e historial** de cada jugador entre partidos.

---

## ¿Cómo funciona?

Un humano sabe que se está jugando un punto porque **oye los golpes**, **ve la bola** y **ve a los jugadores
colocados**. La herramienta hace lo mismo:

| Sentido | Qué detecta | Para qué sirve |
|---|---|---|
| 👂 **Audio** | El "pock" de la pala al golpear | Cuándo hay juego y cuándo hay cada golpe |
| 🧍 **Jugadores** | Posición en metros y postura de cada uno | Formación de saque, quién saca, por qué lado |
| 🟡 **Bola** | Dónde está la bola en cada fotograma | Quién golpea, cómo acaba el punto (en desarrollo) |

### El proceso, paso a paso

`padel analizar` ejecuta estos pasos en orden (`padel/pipeline.py`) y va guardando el progreso para que la
web lo muestre. Cada paso se puede repetir por separado.

| # | Paso | Cómo lo hace | Código |
|---|---|---|---|
| 1 | **Preparar el vídeo** | Saca los metadatos, el audio en mono a 48 kHz y una copia reducida (1280 px de ancho) para analizar, decodificando y codificando en la GPU (NVDEC/NVENC). Varios archivos seguidos se tratan como un único partido. | `ingest.py`, `video.py` |
| 2 | **Calibrar la pista** | Calcula la homografía imagen → metros (pista de 10 × 20 m). Si ya hay un partido calibrado de la misma pista, alinea las líneas blancas con las suyas (ECC sobre máscaras de líneas); si no, se marcan las esquinas en la web. | `court.py` |
| 3 | **Detectar jugadores** | YOLO11-pose en tres pasadas por fotograma: imagen completa para el lado cercano, la mitad lejana ampliada ×2 y la franja del fondo ampliada ×3, para no perder a los jugadores lejanos. Los pies se pasan a metros con la homografía. | `perception/players.py` |
| 4 | **Oír los golpes** | El golpe de pala es un sonido seco entre ~0,8 y 6 kHz: se calcula el *spectral flux* en esa banda, se normaliza (mediana/MAD) y se buscan picos. | `perception/audio_hits.py` |
| 5 | **Detectar los puntos** | Cada 0,5 s se calculan rasgos de audio (golpes cerca) y de jugadores (cuántos hay, velocidad, formación de saque). Un clasificador decide si se está jugando y otro si cada golpe es un saque. Los segmentos se parten por los saques y se unen los primeros saques fallados. | `events/features.py`, `events/model.py`, `events/points.py` |
| 6 | **Quién saca** | Justo antes del saque, el lado que saca es el que tiene un jugador en la red; la posición del sacador dice desde qué mitad saca. | `events/serve.py` |
| 7 | **Quién es quién** | Reconoce a cada jugador por el color de la ropa (histogramas HSV de camiseta, mangas, pantalón y zapatillas) y por la rotación del saque. Basta con nombrar las miniaturas una vez por partido. | `perception/identity.py` |
| 8 | **Seguir la bola** | Red tipo TrackNet (U-Net pequeña sobre 3 fotogramas seguidos → mapa de calor). Un seguimiento elige la bola del punto y descarta las que están paradas en el suelo. | `perception/ball.py`, `perception/ball_track.py` |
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

---

## Instalación

Requisitos: Linux, [uv](https://docs.astral.sh/uv/), `ffmpeg` y una GPU NVIDIA (probado con una RTX 4060 de 8 GB).

```bash
git clone https://github.com/JoelDin/padel-analisis.git
cd padel-analisis
uv sync
```

## Uso

```bash
uv run padel instalar     # una sola vez: la pone en el menú de aplicaciones
```

Desde entonces se abre con un clic en **Padel Recortes**, sin terminal (o con `uv run padel app`). Todo se hace en su ventana:

1. **Nuevo partido**: elige los vídeos (si la cámara lo cortó en varios, todos a la vez) y, si quieres, los nombres.
2. El **análisis** empieza solo. Se puede cerrar la ventana: sigue por detrás y avisa al acabar.
3. **Pista**: comprobar que las líneas caen en su sitio (si no la reconoce, pide que la marques).
4. **Partido**: jugadores, reglas, resultado y quién es quién.
5. **Puntos dudosos** y **¿Quién ganó?**, con el teclado.
6. **Resultados**: montar el vídeo con el marcador y ver las estadísticas.

La pantalla de cada partido dice siempre qué toca ahora.

**Si mueves los vídeos** a otro disco, el partido avisa y los encuentra con un botón. **Si falta memoria**, el análisis no
arranca o se para él solo: nunca deja colgado el ordenador.

### Llevárselo a la web

En Resultados → **Exportar partido** se guarda un `.padel` con los datos y, si se quiere, un vídeo ligero (unos 200 MB por
hora). Se abre en la versión web, se responde ahí, se exporta otra vez y en el programa se trae con **Importar
respuestas**. Lo que ya estuviera respondido no se pierde, y antes se hace una copia de seguridad.

### Órdenes (avanzado)

```bash
uv run padel analizar "ruta/al/partido.MP4"   # analizar y abrir directamente ese partido
uv run padel copia                             # copia de seguridad de todo lo hecho a mano
uv run pytest                                  # tests
python web/build.py _site                      # construir la versión web
```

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

---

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
data/                    vídeos procesados (no se sube al repo)
```

Los vídeos y todo lo que se genera a partir de ellos se quedan en `data/` y no se suben al repositorio.
