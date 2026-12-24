"""Configuración de un partido: reglas, jugadores y rutas de la caché."""

import os
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# PADEL_DATA permite trabajar con otra carpeta de datos (pruebas, otro disco) sin tocar la de siempre
DATA_DIR = Path(os.environ.get("PADEL_DATA") or Path(__file__).resolve().parent.parent / "data").resolve()


class Rules(BaseModel):
    golden_point: bool = True                # True: punto de oro en 40-40; False: ventaja
    games_per_set: int = 6
    tiebreak_points: int = 7                 # tie-break a 7 (diferencia de 2) cuando se llega a 6-6
    sets_to_win: int = 2
    final_set: Literal["normal", "super_tiebreak"] = "normal"
    super_tiebreak_points: int = 10
    # odd_games: en los juegos impares y, al acabar el set, solo si el set tuvo un total de juegos impar
    # odd_games_and_set: en los juegos impares y además siempre al acabar cada set
    # per_set: solo al acabar cada set; never: nunca. El tie-break cuenta como un juego (sin cambios dentro).
    side_change: Literal["odd_games", "odd_games_and_set", "per_set", "never"] = "per_set"

WEB = bool(os.environ.get("PADEL_WEB"))      # versión que corre dentro del navegador: sin ffmpeg, GPU ni procesos


def write_atomic(path: Path, text: str) -> None:
    """Escribe entero o nada: si se corta a mitad, el fichero de antes sigue intacto."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class Match(BaseModel):
    video: str                                         # ruta al vídeo original (nunca se modifica)
    title: str | None = None                           # nombre que se ve en la biblioteca (por defecto, la fecha)
    teams: dict[str, list[str]] = Field(
        default_factory=lambda: {"A": ["A1", "A2"], "B": ["B1", "B2"]})
    rules: Rules = Field(default_factory=Rules)
    first_server_team: Literal["A", "B"] | None = None  # pareja que saca el primer punto del partido
    drive: dict[str, str] = Field(default_factory=dict)  # quién juega en el lado derecho de cada pareja, p.ej. {"A": "Ana"}
    drive_by_set: list[dict[str, str]] = Field(default_factory=list)  # lo mismo para cada set (si cambian entre sets)
    first_servers_by_set: list[dict[str, str]] = Field(default_factory=list)  # quién saca el 1er juego de cada pareja en cada set
    set_times: list[tuple[float | None, float | None]] = Field(default_factory=list)  # (inicio, fin) de cada set (s)
    start_time: float = 0.0                             # segundo en que empieza el partido de verdad
    known_result: list[tuple[int, int]] | None = None   # p.ej. [(7,6),(6,7),(7,5)] para validar
    non_scoring: list[tuple[float, float]] = Field(default_factory=list)  # tramos jugados que no cuentan (peloteo, sorteo del saque)


    def outside_sets(self) -> list[tuple[float, float]]:
        """Tramos que no son partido según los tiempos de los sets: antes del primero, descansos entre sets
        (si se sabe dónde acaba uno y empieza el siguiente) y después del último que tenga fin."""
        T = self.set_times
        if not T:
            return []
        out = []
        if T[0][0] is not None:
            out.append((float("-inf"), T[0][0] - 1.0))
        for (_, e), (s, _) in zip(T[:-1], T[1:]):
            if e is not None and s is not None:
                out.append((e + 1.0, s - 1.0))
        last = T[-1][1]
        if last is not None and (self.known_result is None or len(T) >= len(self.known_result)):
            out.append((last + 1.0, float("inf")))
        return out

    def counts(self, t: float) -> bool:
        """¿Puede haber un punto que empiece en t? (no está en un tramo que no cuenta ni fuera de los sets)"""
        return not any(a <= t < b for a, b in self.non_scoring + self.outside_sets())


class MatchDir:
    """Carpeta de caché de un vídeo: data/<video_id>/."""

    def __init__(self, video_id: str):
        self.id = video_id
        self.root = DATA_DIR / video_id

    def __truediv__(self, name: str) -> Path:
        return self.root / name

    @property
    def match(self) -> Match:
        m = Match.model_validate_json((self / "match.json").read_text())
        mine = self / "videos.ffconcat"         # la lista de vídeos es la de esta carpeta, aunque se haya copiado o movido
        if Path(m.video).name == mine.name and m.video != str(mine) and mine.exists():
            m.video = str(mine)
        return m

    def save_match(self, match: Match) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        write_atomic(self / "match.json", match.model_dump_json(indent=2))

    @staticmethod
    def all() -> list["MatchDir"]:
        if not DATA_DIR.exists():
            return []
        return [MatchDir(p.name) for p in sorted(DATA_DIR.iterdir())
                if not p.name.startswith(".") and (p / "match.json").exists()]
