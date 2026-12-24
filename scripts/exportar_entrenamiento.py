"""Guarda lo aprendido de los partidos etiquetados y revisados en padel/events/entrenamiento.npz, para que la
detección de puntos funcione en un ordenador que no tenga esos partidos. Solo lleva números (huecos entre golpes,
posiciones de los jugadores…), nada del vídeo ni de quién juega. Hay que repetirlo si se etiqueta más o si cambian
los rasgos.

uso: uv run python scripts/exportar_entrenamiento.py [etiquetas.json]

El fichero opcional trae etiquetas de partidos de data/ que no tienen labels.json (formato en padel/events/labels.py).
"""
import json
import sys
from pathlib import Path

from padel.events.labels import from_file
from padel.events.model import BUNDLED, save_bundled

path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
extra = [(k, from_file(k, path)) for k in json.loads(path.read_text())] if path else []
n = save_bundled(extra=extra)
print(f"{BUNDLED}: {n} puntos, {BUNDLED.stat().st_size / 1e6:.1f} MB")
