"""Local transcription of short, explicitly supplied study recordings."""

from dataclasses import dataclass
from threading import Lock
from typing import Any, Callable

import numpy as np

from .audio import TARGET_RATE, rms


class SpeechError(RuntimeError):
    """A model could not be loaded or a recording could not be decoded."""


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    duration_seconds: float


def _load_model():
    from faster_whisper import WhisperModel

    return WhisperModel("base", device="cpu", compute_type="int8",
                        cpu_threads=2, num_workers=1)


class RussianTranscriber:
    """Reuse a multilingual Whisper model, with serialized inference."""

    def __init__(self, model_factory: Callable[[], Any] = _load_model):
        self._model_factory = model_factory
        self._model = None
        self._lock = Lock()

    def transcribe(self, samples: np.ndarray) -> Transcript:
        # Copy: the third-party decoder must not mutate the caller's buffer.
        audio = np.array(samples, dtype=np.float32, copy=True, order="C")
        if audio.ndim != 1:
            raise ValueError("Ожидается моноаудио 16 кГц.")
        if not np.isfinite(audio).all():
            raise ValueError("Аудио содержит некорректные отсчёты.")
        duration = audio.size / TARGET_RATE
        if duration > 30:
            raise ValueError("Максимальная длительность — 30 секунд.")
        if not audio.size:
            return Transcript("", duration)
        if np.max(np.abs(audio)) > 1:
            raise ValueError("Отсчёты должны находиться в диапазоне [-1, 1].")
        if rms(audio) < 0.001:
            return Transcript("", duration)

        with self._lock:
            if self._model is None:
                try:
                    self._model = self._model_factory()
                except Exception as exc:
                    raise SpeechError("Не удалось загрузить модель Whisper. "
                                      "Проверьте установку и доступ к файлам модели.") from exc
            try:
                segments, _ = self._model.transcribe(
                    audio,
                    language="ru",
                    task="transcribe",
                    beam_size=1,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    condition_on_previous_text=False,
                    word_timestamps=False,
                    temperature=0.0,
                )
                text = " ".join(s.text.strip() for s in segments if s.text.strip())
            except Exception as exc:
                raise SpeechError("Не удалось распознать аудио.") from exc
        return Transcript(text, duration)
