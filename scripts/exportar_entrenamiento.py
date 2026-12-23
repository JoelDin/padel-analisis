"""Guarda lo aprendido de los partidos etiquetados a mano en padel/events/entrenamiento.npz, para que la
detección de puntos funcione en un ordenador que no tenga esos partidos. Solo lleva números (huecos entre golpes,
posiciones de los jugadores…), nada del vídeo. Hay que repetirlo si se etiqueta más o si cambian los rasgos.

uso: uv run python scripts/exportar_entrenamiento.py
"""
from padel.events.model import BUNDLED, save_bundled

n = save_bundled()
print(f"{BUNDLED}: {n} puntos, {BUNDLED.stat().st_size / 1e6:.1f} MB")
