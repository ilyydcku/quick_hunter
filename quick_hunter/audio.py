"""Explicit, bounded audio capture for authorized study sessions."""

import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


SAMPLE_RATE = 48_000
TARGET_RATE = 16_000


def to_mono_16k(frames: np.ndarray) -> np.ndarray:
    """Convert 48 kHz frames x channels to normalized 16 kHz mono."""
    samples = np.asarray(frames, dtype=np.float32)
    if samples.ndim != 2 or not samples.shape[0] or not samples.shape[1]:
        raise ValueError("Expected nonempty frames x channels.")
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite audio samples.")
    mono = samples.mean(axis=1, dtype=np.float32)
    return np.clip(resample_poly(mono, 1, 3), -1, 1).astype(np.float32)


def rms(samples: np.ndarray) -> float:
    values = np.asarray(samples, dtype=np.float64)
    if not values.size:
        return 0.0
    return float(np.sqrt(np.mean(values ** 2)))


def save_wav(path: Path, samples: np.ndarray) -> None:
    """Save a mono PCM16 WAV, refusing to overwrite an existing file."""
    values = np.asarray(samples, dtype=np.float32)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite mono audio.")
    pcm = np.rint(np.clip(values, -1, 1) * 32767).astype("<i2")
    with path.open("xb") as target:
        with wave.open(target, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(TARGET_RATE)
            output.writeframes(pcm.tobytes())


def capture(seconds: int) -> np.ndarray:
    """Capture a short sample from the default Windows playback endpoint."""
    if not 1 <= seconds <= 30:
        raise ValueError("Duration must be between 1 and 30 seconds.")
    if sys.platform != "win32":
        raise RuntimeError("Захват системного звука поддерживается на Windows.")
    import soundcard as sc

    speaker = sc.default_speaker()
    if speaker is None:
        raise RuntimeError("Не найдено устройство воспроизведения.")
    microphone = sc.get_microphone(id=speaker.id, include_loopback=True)
    if not microphone.isloopback:
        raise RuntimeError("Устройство не является WASAPI loopback.")
    print(f"Запись системного звука: {speaker.name}, {seconds} с.", flush=True)
    with microphone.recorder(samplerate=SAMPLE_RATE) as recorder:
        frames = recorder.record(numframes=seconds * SAMPLE_RATE)
    return to_mono_16k(frames)
