"""Transcribe a user-selected 16 kHz PCM16 mono WAV file locally."""

import argparse
import time
import wave
from pathlib import Path

import numpy as np

from .audio import TARGET_RATE
from .speech import RussianTranscriber, SpeechError


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate(),
                source.getcomptype()) != (1, 2, TARGET_RATE, "NONE"):
            raise ValueError("Требуется WAV: mono, PCM16, 16 кГц.")
        count = source.getnframes()
        if not 0 < count <= 30 * TARGET_RATE:
            raise ValueError("Длительность записи должна быть больше 0 и не более 30 секунд.")
        raw = source.readframes(count)
        if len(raw) != count * 2:
            raise ValueError("WAV-файл повреждён или обрезан.")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def main() -> int:
    parser = argparse.ArgumentParser(description="Локальная расшифровка учебной записи.")
    parser.add_argument("file", type=Path, help="Разрешённая к обработке WAV-запись")
    args = parser.parse_args()
    try:
        audio = read_wav(args.file)
        print("Распознавание. При первом запуске возможна загрузка модели.", flush=True)
        start = time.perf_counter()
        result = RussianTranscriber().transcribe(audio)
        elapsed = time.perf_counter() - start
        print(result.text or "Речь не распознана.")
        print(f"Аудио: {result.duration_seconds:.2f} с; обработка: {elapsed:.2f} с.")
        return 0
    except (OSError, EOFError, wave.Error, ValueError, SpeechError) as exc:
        print(f"Ошибка: {exc}")
        return 1
    except KeyboardInterrupt:
        print("\nОтменено.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
