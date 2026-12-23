"""Tablas parquet del partido (jugadores y golpes): lectura que no se rompe con ficheros vacíos o dañados y
escritura entera o nada."""

import os
import threading
from pathlib import Path

import pandas as pd

PLAYER_COLS = {"t": "float64", "conf": "float64", "src": "int64", "x1": "float32", "y1": "float32", "x2": "float32",
               "y2": "float32", "fx": "float32", "fy": "float32", "cx": "float32", "cy": "float32", "kp": "object"}
HIT_COLS = {"t": "float64", "z": "float64"}


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Escribe entero o nada: si se corta a mitad, la tabla de antes sigue intacta."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        df.to_parquet(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def empty(cols: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in cols.items()})


def _read(path: Path, cols: dict[str, str], redo: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"falta {path.name}: {redo}")
    try:
        df = pd.read_parquet(path)
    except Exception as e:          # pyarrow lanza de todo según por dónde esté cortado
        raise ValueError(f"{path.name} está dañado: {redo}") from e
    if not len(df):                 # sin detecciones: antes se guardaba hasta sin columnas
        return empty(cols)
    if lost := [c for c in cols if c not in df.columns]:
        raise ValueError(f"a {path.name} le faltan datos ({', '.join(lost)}): {redo}")
    return df


def read_players(path: Path) -> pd.DataFrame:
    return _read(path, PLAYER_COLS, "vuelve a detectar a los jugadores")


def read_hits(path: Path) -> pd.DataFrame:
    return _read(path, HIT_COLS, "vuelve a preparar el vídeo")
