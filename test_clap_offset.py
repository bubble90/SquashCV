"""Tests for clap_offset.py. Run with:  python test_clap_offset.py"""

import os
import tempfile
import unittest
import wave

import numpy as np

from clap_offset import ClapNotFoundError, find_offset_files


def clap(rate):
    """The same 80 ms decaying clap sound at any sample rate."""
    t = np.arange(int(0.08 * rate)) / rate
    s = sum(np.sin(2 * np.pi * f * t + ph)
            for f, ph in ((900, 0.0), (1700, 1.0), (2900, 2.0), (4300, 0.5)))
    s = s * np.exp(-t / 0.008)
    return 0.8 * s / np.abs(s).max()


def write_track(path, rate=16000, duration=4.0, clap_at=None, noise=0.0, seed=0):
    x = noise * np.random.default_rng(seed).standard_normal(int(duration * rate))
    if clap_at is not None:
        c = clap(rate)
        i = round(clap_at * rate)
        x[i:i + len(c)] += c
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


class ClapOffsetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def offset(self, a, b):
        pa, pb = os.path.join(self.tmp.name, "a.wav"), os.path.join(self.tmp.name, "b.wav")
        write_track(pa, **a)
        write_track(pb, **b)
        return find_offset_files(pa, pb, verbose=False)

    def check(self, a, b, expected):
        self.assertAlmostEqual(self.offset(a, b), expected, delta=0.001)

    def test_clean_clap_on_silence(self):
        self.check(dict(clap_at=1.0), dict(clap_at=1.75), 0.75)

    def test_clap_in_white_noise(self):
        self.check(dict(clap_at=2.0, noise=0.02, seed=1),
                   dict(clap_at=3.3, noise=0.02, seed=2), 1.3)

    def test_different_sample_rates(self):
        self.check(dict(rate=44100, clap_at=1.5), dict(rate=48000, clap_at=2.25), 0.75)

    def test_zero_offset(self):
        self.check(dict(clap_at=2.0), dict(clap_at=2.0), 0.0)

    def test_50ms_offset(self):
        self.check(dict(clap_at=2.0), dict(clap_at=2.05), 0.05)

    def test_30s_offset(self):
        self.check(dict(clap_at=1.0, duration=33), dict(clap_at=31.0, duration=33), 30.0)

    def test_negative_offset(self):
        # A started 4.5 s before B, so the clap is earlier in B's timeline.
        self.check(dict(clap_at=6.0, duration=8), dict(clap_at=1.5, duration=8), -4.5)

    def test_clap_in_one_track_only(self):
        with self.assertRaises(ClapNotFoundError):
            self.offset(dict(clap_at=2.0, noise=0.02, seed=1), dict(noise=0.02, seed=2))


if __name__ == "__main__":
    unittest.main()
