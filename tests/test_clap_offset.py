"""Tests for camera_setup/clap_offset.py. Run with:  uv run pytest tests/test_clap_offset.py"""

import wave

import numpy as np
import pytest

from camera_setup import clap_offset
from camera_setup.clap_offset import OffsetNotFoundError, find_offset_files


def clap(rate, tone=1.0):
    """An 80 ms decaying clap sound at any sample rate. Another tone gives another waveform."""
    t = np.arange(int(0.08 * rate)) / rate
    s = sum(
        np.sin(2 * np.pi * f * tone * t + ph)
        for f, ph in ((900, 0.0), (1700, 1.0), (2900, 2.0), (4300, 0.5))
    )
    s = s * np.exp(-t / 0.008)
    return s / np.abs(s).max()


def write_track(
    path,
    clap_times=(),
    rate=16000,
    duration=4.0,
    noise=0.0,
    seed=0,
    volume=0.8,
    tone=1.0,
):
    """Write a sound file with claps at the given times. Claps outside the file are left out."""
    x = noise * np.random.default_rng(seed).standard_normal(int(duration * rate))
    c = volume * clap(rate, tone)
    for clap_time in clap_times:
        i = round(clap_time * rate)
        if 0 <= i <= len(x) - len(c):
            x[i : i + len(c)] += c
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def hit_times(seconds, seed=0):
    """Irregular times, about one per second, like the hits of a rally."""
    gaps = np.random.default_rng(seed).uniform(0.4, 1.6, int(seconds * 2))
    times = np.cumsum(gaps)
    return times[times < seconds]


@pytest.fixture
def offset_of(tmp_path):
    """Gives a function that writes two tracks and returns the offset found between them."""

    def find(track_a, track_b):
        write_track(tmp_path / "a.wav", **track_a)
        write_track(tmp_path / "b.wav", **track_b)
        return find_offset_files(tmp_path / "a.wav", tmp_path / "b.wav")

    return find


@pytest.mark.parametrize("offset", [0.0, 0.05, 7.3, -7.3, 28.62])
def test_the_offset_is_found_although_the_devices_sound_different(offset_of, offset):
    hits = hit_times(100) - 30  # some hits are before the start of A
    found = offset_of(
        {"clap_times": hits, "duration": 60, "noise": 0.02, "seed": 1},
        {
            "clap_times": hits + offset,
            "duration": 60,
            "noise": 0.004,
            "seed": 2,
            "rate": 48000,
            "volume": 0.1,
            "tone": 1.2,
        },
    )
    assert found == pytest.approx(offset, abs=0.005)


@pytest.mark.parametrize("offset", [-40.0, 12.0])
def test_recordings_of_very_different_lengths(offset_of, offset):
    # At -40 all of B is also in A. At 12 only its last 8 seconds are.
    hits = hit_times(100) - 30
    long_track = {"clap_times": hits, "duration": 70, "noise": 0.01, "seed": 1}
    short_track = {
        "clap_times": hits + offset,
        "duration": 20,
        "noise": 0.01,
        "seed": 2,
    }
    assert offset_of(long_track, short_track) == pytest.approx(offset, abs=0.005)


@pytest.mark.parametrize("claps_b", [[77.0], []])
def test_one_clap_in_each_recording_proves_nothing(offset_of, claps_b):
    with pytest.raises(OffsetNotFoundError):
        offset_of(
            {"clap_times": [30.0], "duration": 120, "noise": 0.004, "seed": 1},
            {
                "clap_times": claps_b,
                "duration": 120,
                "noise": 0.004,
                "seed": 2,
                "tone": 1.3,
            },
        )


def test_more_is_read_until_the_result_is_clear(offset_of, monkeypatch):
    monkeypatch.setattr(clap_offset, "FIRST_READ_SECONDS", 10)
    seconds_read = []
    read_audio = clap_offset.read_audio

    def recorded_read_audio(path, max_seconds):
        seconds_read.append(max_seconds)
        return read_audio(path, max_seconds)

    monkeypatch.setattr(clap_offset, "read_audio", recorded_read_audio)
    # The first 10 seconds have no sound in common
    hits = hit_times(70)
    found = offset_of(
        {"clap_times": hits, "duration": 70, "noise": 0.01, "seed": 1},
        {"clap_times": hits + 15, "duration": 70, "noise": 0.01, "seed": 2},
    )
    assert found == pytest.approx(15, abs=0.005)
    assert seconds_read[:2] == [10, 10] and seconds_read[-1] > 10


def test_different_sessions_are_refused(offset_of):
    with pytest.raises(OffsetNotFoundError, match="do not clearly line up"):
        offset_of(
            {
                "clap_times": hit_times(60, seed=1),
                "duration": 60,
                "noise": 0.01,
                "seed": 1,
            },
            {
                "clap_times": hit_times(60, seed=2),
                "duration": 60,
                "noise": 0.01,
                "seed": 2,
            },
        )


@pytest.mark.parametrize("duration", [0.01, 4.0])
def test_a_silent_or_very_short_recording_is_refused(offset_of, duration):
    with pytest.raises(OffsetNotFoundError, match="not have enough sounds in common"):
        offset_of({"clap_times": [1.0]}, {"duration": duration})


def test_a_file_that_cannot_be_decoded_is_named(tmp_path):
    (tmp_path / "broken.mov").write_text("not a video")
    with pytest.raises(RuntimeError, match="broken.mov"):
        find_offset_files(tmp_path / "broken.mov", tmp_path / "broken.mov")
