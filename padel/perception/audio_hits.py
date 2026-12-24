"""Candidatos a golpe a partir del audio.

El impacto de la pala es un transitorio seco con energía entre ~0.8 y 6 kHz. Calculamos el
spectral flux en esa banda, lo normalizamos de forma robusta (mediana/MAD) y tomamos picos.
Salen también botes, golpes de la pista vecina, gritos... de eso se encargan las etapas
siguientes (fusión con bola/pose y un clasificador entrenado con etiquetas).
"""

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

HOP_S = 0.005
NFFT = 1024
BAND_HZ = (800, 6000)
CHUNK_FRAMES = 4_000   # 20 s por bloque: con más, gasta mucha memoria y va más lento


def onset_strength(wav_path) -> tuple[np.ndarray, float]:
    """Spectral flux en banda, un valor por frame de HOP_S. Devuelve (flux, offset_s del frame 0).

    Se lee por bloques solapando NFFT-hop muestras para que el frame k empiece exactamente en
    k*hop: así no hay deriva de tiempo en vídeos largos.
    """
    sr = sf.info(wav_path).samplerate
    hop = int(sr * HOP_S)
    f = np.fft.rfftfreq(NFFT, 1 / sr)
    band = (f > BAND_HZ[0]) & (f < BAND_HZ[1])
    win = signal.get_window("hann", NFFT).astype(np.float32)
    out, prev_mag, tail = [], None, np.zeros(0, np.float32)
    with sf.SoundFile(wav_path) as fh:
        while True:
            x = fh.read(CHUNK_FRAMES * hop, dtype="float32")
            if len(x) == 0:
                break
            buf = np.concatenate([tail, x])
            n = (len(buf) - NFFT) // hop + 1
            if n <= 0:
                break
            frames = np.lib.stride_tricks.sliding_window_view(buf, NFFT)[::hop][:n]
            mag = np.log1p(np.abs(np.fft.rfft(frames * win, axis=1))[:, band] * 1000)
            ref = np.vstack([mag[:1] if prev_mag is None else prev_mag, mag[:-1]])
            out.append(np.maximum(0, mag - ref).sum(1))
            prev_mag, tail = mag[-1:], buf[n * hop:]
    return np.concatenate(out) if out else np.zeros(0, np.float32), NFFT / 2 / sr


def detect_hits(wav_path, min_z: float = 5.0, min_gap_s: float = 0.15) -> pd.DataFrame:
    """Devuelve DataFrame con t (s) y z (fuerza normalizada robusta)."""
    flux, offset = onset_strength(wav_path)
    if not len(flux):
        return pd.DataFrame({"t": np.zeros(0), "z": np.zeros(0)})
    sr = sf.info(wav_path).samplerate
    hop_s = int(sr * HOP_S) / sr         # el paso de verdad: con 44,1 kHz no son 5 ms justos y se iría desviando
    med = np.median(flux)
    mad = np.median(np.abs(flux - med)) * 1.4826 + 1e-9
    z = (flux - med) / mad
    peaks, props = signal.find_peaks(z, height=min_z, distance=int(min_gap_s / HOP_S))
    return pd.DataFrame({"t": peaks * hop_s + offset, "z": props["peak_heights"]})


def hit_rate(hits: pd.DataFrame, duration: float, step: float = 0.5, window: float = 4.0) -> pd.DataFrame:
    """Golpes por segundo en una ventana deslizante: la señal base de 'se está jugando'."""
    t = np.arange(0, duration, step)
    ht = hits["t"].to_numpy()
    lo = np.searchsorted(ht, t - window / 2)
    hi = np.searchsorted(ht, t + window / 2)
    return pd.DataFrame({"t": t, "rate": (hi - lo) / window})
