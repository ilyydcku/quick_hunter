import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from quick_hunter.audio import save_wav
from quick_hunter.speech import RussianTranscriber, SpeechError
from quick_hunter.speech_demo import read_wav


class SpeechTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.full(16000, 0.1, dtype=np.float32)
        self.model = Mock()
        self.model.transcribe.side_effect = lambda *a, **kw: (
            iter([SimpleNamespace(text=" Привет "), SimpleNamespace(text=""),
                  SimpleNamespace(text=" мир ")]), None)
        self.factory = Mock(return_value=self.model)
        self.stt = RussianTranscriber(self.factory)

    def test_transcript_and_settings(self):
        result = self.stt.transcribe(self.audio)
        self.assertEqual(result.text, "Привет мир")
        self.assertEqual(result.duration_seconds, 1)
        args, kwargs = self.model.transcribe.call_args
        np.testing.assert_array_equal(args[0], self.audio)
        self.assertEqual(kwargs["language"], "ru")
        self.assertTrue(kwargs["vad_filter"])
        self.assertFalse(kwargs["condition_on_previous_text"])
        self.assertFalse(kwargs["word_timestamps"])

    def test_model_reused(self):
        self.stt.transcribe(self.audio)
        self.stt.transcribe(self.audio)
        self.factory.assert_called_once()

    def test_empty_and_quiet_audio_skip_model(self):
        for audio in (np.array([]), np.zeros(16000), np.full(16000, 0.0001)):
            self.assertEqual(self.stt.transcribe(audio).text, "")
        self.factory.assert_not_called()

    def test_invalid_audio(self):
        for audio in (np.ones((1, 2)), np.array([np.nan]), np.array([2.0]),
                      np.zeros(480001)):
            with self.subTest(shape=audio.shape), self.assertRaises(ValueError):
                self.stt.transcribe(audio)
        self.factory.assert_not_called()

    def test_load_failure(self):
        self.factory.side_effect = OSError("offline")
        with self.assertRaises(SpeechError):
            self.stt.transcribe(self.audio)
        self.factory.side_effect = None
        self.assertEqual(self.stt.transcribe(self.audio).text, "Привет мир")

    def test_lazy_decoder_failure(self):
        def failed_segments():
            yield SimpleNamespace(text="partial")
            raise RuntimeError("decoder failure")
        self.model.transcribe.side_effect = None
        self.model.transcribe.return_value = failed_segments(), None
        with self.assertRaises(SpeechError):
            self.stt.transcribe(self.audio)

    def test_no_segments(self):
        self.model.transcribe.side_effect = None
        self.model.transcribe.return_value = iter([]), None
        self.assertEqual(self.stt.transcribe(self.audio).text, "")

    def test_input_buffer_not_mutated(self):
        before = self.audio.copy()
        def mutate(samples, **kwargs):
            samples[:] = 0
            return iter([]), None
        self.model.transcribe.side_effect = mutate
        self.stt.transcribe(self.audio)
        np.testing.assert_array_equal(self.audio, before)


class WavTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.wav"
            original = np.array([-0.5, 0, 0.5], dtype=np.float32)
            save_wav(path, original)
            np.testing.assert_allclose(read_wav(path), original, atol=1 / 32768)

    def test_wrong_format(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stereo.wav"
            with wave.open(str(path), "wb") as output:
                output.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
                output.writeframes(b"\x00" * 4)
            with self.assertRaises(ValueError):
                read_wav(path)

    def test_empty_wav(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.wav"
            with wave.open(str(path), "wb") as output:
                output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            with self.assertRaises(ValueError):
                read_wav(path)
