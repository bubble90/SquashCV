"""
Find the time offset between two recordings from the sounds they share. No clap is needed.

Usage: uv run camera_setup/clap_offset.py <recording A> <recording B>

Offset = time of a sound in B - time of the same sound in A, each measured from the start of its
own audio. Positive means B started recording first.

Two devices record the same sound with a different tone, echo and volume, so the waveforms
themselves rarely match. What does match is when sounds start: every ball hit, step and voice.
Each recording is reduced to a curve that jumps up whenever a sound starts, and one curve is slid
along the other to find where they agree best.

Dependencies: numpy and the ffmpeg binary.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

# Both recordings are resampled to this rate, in Hz
SAMPLE_RATE = 16_000

# Seconds read from the start of each recording. If the result is not clear, this is doubled
# until it is, or until both recordings have been read to the end.
FIRST_READ_SECONDS = 120

# Only these frequencies, in Hz, are compared. Ball hits are loud here, and rumble is not.
LOWEST_FREQUENCY, HIGHEST_FREQUENCY = 1000, 6000

# Points per second of the curves that are compared
CURVE_RATE = 1000

# A sound starts where the volume rises within this many points of the curve (10 ms)
RISE_POINTS = 10

# Added to the volume, as a fraction of full scale, so that changes in near silence do not count
QUIET_VOLUME = 1e-4

# Offsets that leave less than this fraction of the shorter curve to compare are not considered,
# because a short overlap can agree by chance
MIN_OVERLAP_FRACTION = 0.25

# The best offset must score this many times higher than any other. On real
# recordings wrong results scored up to 1.4 times higher, and 2 minutes of sound scored about 9.
MIN_CLARITY = 3.0

# No single moment, this many seconds long, may supply more than this fraction of the agreement.
# Any two loud sounds line up at some offset, so one pair proves nothing. On real recordings one
# moment supplied up to 0.13, and with one unrelated sound in each recording it supplied all of it.
MOMENT_SECONDS = 0.5
MAX_MOMENT_FRACTION = 0.5

# Offsets this close to the best one, in seconds, belong to the same peak
PEAK_HALF_WIDTH_SECONDS = 0.1


class OffsetNotFoundError(RuntimeError):
    """
    Raised when the sounds of the two recordings do not clearly line up.
    """


def read_audio(file_path: str | Path, max_seconds: float) -> np.ndarray:
    """
    Decode the start of a video or audio file to mono.

    Arguments:
    file_path: (str | Path) video or audio file
    max_seconds: (float) seconds to read. Shorter files are read to the end.

    Return:
    (np.ndarray) float32 samples at SAMPLE_RATE
    """

    # -vn drops the video, -ac 1 mixes to mono, f32le is raw 32-bit float samples
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(file_path), "-vn"]
    command += [
        "-t",
        str(max_seconds),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "-",
    ]
    result = subprocess.run(command, check=False, capture_output=True)
    if result.returncode != 0:
        error_message = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg could not decode the sound of '{file_path}': {error_message}"
        )
    return np.frombuffer(result.stdout, dtype="<f4")


def sound_start_curve(audio: np.ndarray) -> np.ndarray:
    """
    Measure how sharply the volume rises at every moment.

    Arguments:
    audio: (np.ndarray) samples at SAMPLE_RATE

    Return:
    (np.ndarray) CURVE_RATE values per second, 0 where the volume is steady or falling. Empty if
    the audio is too short.
    """

    samples_per_point = SAMPLE_RATE // CURVE_RATE
    point_count = len(audio) // samples_per_point
    if point_count <= 2 * RISE_POINTS:
        return np.zeros(0)

    spectrum = np.fft.rfft(audio)
    frequencies = np.fft.rfftfreq(len(audio), 1 / SAMPLE_RATE)
    spectrum[(frequencies < LOWEST_FREQUENCY) | (frequencies > HIGHEST_FREQUENCY)] = 0
    filtered_audio = np.fft.irfft(spectrum, len(audio))

    points = filtered_audio[: point_count * samples_per_point].reshape(point_count, -1)
    # Averaging over the length of a rise makes the curve steady enough to compare
    power = np.convolve(
        (points**2).mean(axis=1), np.ones(RISE_POINTS) / RISE_POINTS, "valid"
    )
    # On a log scale a rise does not depend on how loud the recording is. The power can come out
    # just below zero from rounding.
    log_volume = np.log(np.sqrt(np.maximum(power, 0)) + QUIET_VOLUME)
    return np.maximum(log_volume[RISE_POINTS:] - log_volume[:-RISE_POINTS], 0)


def align_curves(curve_a: np.ndarray, curve_b: np.ndarray) -> tuple[float, float]:
    """
    Slide one curve along the other and find where they agree best.

    Arguments:
    curve_a, curve_b: (np.ndarray) outputs of sound_start_curve

    Return:
    (tuple[float, float]) offset in seconds, and clarity: how many times higher it scores than the
    best offset elsewhere. Clarity is 0 if they do not have several sounds in common.
    """

    if (
        len(curve_a) == 0
        or len(curve_b) == 0
        or np.ptp(curve_a) == 0
        or np.ptp(curve_b) == 0
    ):
        return 0.0, 0.0

    curve_a = curve_a - curve_a.mean()
    curve_b = curve_b - curve_b.mean()

    # Every shift of B against A at once, with an FFT. It is padded so that no shift wraps around.
    shifts = np.arange(-(len(curve_a) - 1), len(curve_b))
    fft_size = 1 << len(shifts).bit_length()
    spectrum_a = np.fft.rfft(curve_a, fft_size)
    spectrum_b = np.fft.rfft(curve_b, fft_size)
    # Negative shifts are at the end of the FFT output, which is where negative indices point
    agreement = np.fft.irfft(spectrum_b * np.conj(spectrum_a), fft_size)[shifts]

    # Chance agreement grows with the square root of the overlap, so divide by that
    overlap = np.minimum(len(curve_a), len(curve_b) - shifts) - np.maximum(0, -shifts)
    scores = agreement / np.sqrt(overlap)
    scores[overlap < MIN_OVERLAP_FRACTION * min(len(curve_a), len(curve_b))] = 0

    best_index = int(np.argmax(scores))
    best_score = scores[best_index]
    best_shift = int(shifts[best_index])
    if best_score <= 0 or depends_on_one_moment(curve_a, curve_b, best_shift):
        return 0.0, 0.0

    peak_half_width = round(PEAK_HALF_WIDTH_SECONDS * CURVE_RATE)
    other_scores = scores.copy()
    other_scores[
        max(0, best_index - peak_half_width) : best_index + peak_half_width + 1
    ] = 0
    # The small number avoids dividing by zero when nothing else agrees at all
    clarity = best_score / max(other_scores.max(), 1e-9 * best_score)
    return best_shift / CURVE_RATE, float(clarity)


def depends_on_one_moment(curve_a: np.ndarray, curve_b: np.ndarray, shift: int) -> bool:
    """
    Check whether the curves agree at a shift only because of one short moment.

    Arguments:
    curve_a, curve_b: (np.ndarray) outputs of sound_start_curve with their means subtracted
    shift: (int) points that B is moved against A

    Return:
    (bool) True if one moment supplies more than MAX_MOMENT_FRACTION of the agreement
    """

    overlap_a = curve_a[max(0, -shift) :]
    overlap_b = curve_b[max(0, shift) :]
    overlap = min(len(overlap_a), len(overlap_b))
    agreement = overlap_a[:overlap] * overlap_b[:overlap]
    moment_points = min(overlap, round(MOMENT_SECONDS * CURVE_RATE))
    moment_agreement = np.convolve(agreement, np.ones(moment_points), "valid")
    return bool(moment_agreement.max() > MAX_MOMENT_FRACTION * agreement.sum())


def find_offset_files(file_path_a: str | Path, file_path_b: str | Path) -> float:
    """
    Find the offset between two files. Raises OffsetNotFoundError if it is not clear.

    Arguments:
    file_path_a, file_path_b: (str | Path) recordings A and B

    Return:
    (float) time of a sound in B minus its time in A, in seconds
    """

    seconds_to_read = FIRST_READ_SECONDS
    while True:
        audio_a = read_audio(file_path_a, seconds_to_read)
        audio_b = read_audio(file_path_b, seconds_to_read)
        offset_seconds, clarity = align_curves(
            sound_start_curve(audio_a), sound_start_curve(audio_b)
        )
        if clarity >= MIN_CLARITY:
            return offset_seconds
        # Half a second of slack, because a decoded file can be slightly shorter than asked for
        if max(len(audio_a), len(audio_b)) < (seconds_to_read - 0.5) * SAMPLE_RATE:
            if clarity == 0:
                raise OffsetNotFoundError(
                    "the two recordings do not have enough sounds in common to line them up. "
                    "Check that both recorded the same session with sound."
                )
            raise OffsetNotFoundError(
                f"the sounds of the two recordings do not clearly line up (the best offset, "
                f"{offset_seconds:+.2f} s, scores {clarity:.1f} times higher than the next, and "
                f"{MIN_CLARITY:g} is needed). Check that both recorded the same session with sound."
            )
        seconds_to_read *= 2


def main(argv: list[str] | None = None) -> None:
    """
    Parse the command line, then print the offset. Exits with code 1 on an error.

    Arguments:
    argv: (list[str] | None) command line arguments, or None to use sys.argv
    """

    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("a", help="recording A (video or audio file)")
    parser.add_argument("b", help="recording B (video or audio file)")
    args = parser.parse_args(argv)

    try:
        offset_seconds = find_offset_files(args.a, args.b)
    except FileNotFoundError:
        sys.exit("Error: ffmpeg was not found on PATH")
    except RuntimeError as error:
        sys.exit(f"Error: {error}")
    print(f"Offset (B - A): {offset_seconds:+.3f} s")


if __name__ == "__main__":
    main()
