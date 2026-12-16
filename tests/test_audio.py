import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from quick_hunter.audio import capture, rms, save_wav, to_mono_16k


class AudioTests(unittest.TestCase):
    def test_length_and_dtype(self):
        output = to_mono_16k(np.zeros((48000, 2), dtype=np.float32))
        self.assertEqual(output.shape, (16000,))
        self.assertEqual(output.dtype, np.float32)

    def test_downmix(self):
        frames = np.column_stack((np.ones(4800), -np.ones(4800)))
        np.testing.assert_array_equal(to_mono_16k(frames), np.zeros(1600))

    def test_invalid_shape(self):
        for frames in (np.zeros(4), np.zeros((0, 2)), np.zeros((4, 0))):
            with self.assertRaises(ValueError):
                to_mono_16k(frames)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            to_mono_16k(np.array([[np.nan, 0.0]]))

    def test_rms(self):
        self.assertAlmostEqual(rms(np.array([-0.5, 0.5])), 0.5)
        self.assertEqual(rms(np.array([])), 0.0)

    def test_wave_format_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.wav"
            save_wav(path, np.array([0, 0.5, -0.5]))
            with wave.open(str(path), "rb") as f:
                self.assertEqual(f.getparams()[:4], (1, 2, 16000, 3))
            with self.assertRaises(FileExistsError):
                save_wav(path, np.ones(1))

    def test_invalid_duration(self):
        for duration in (0, 31):
            with self.assertRaises(ValueError):
                capture(duration)

    def test_unsupported_platform(self):
        with patch("quick_hunter.audio.sys.platform", "linux"):
            with self.assertRaises(RuntimeError):
                capture(1)
