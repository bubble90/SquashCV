#!/usr/bin/env python3
"""
Find the time offset between two recordings from a shared clap.

Usage: python clap_offset.py <recording A> <recording B>

Offset = clap time in B - clap time in A, each measured from the start of its
own stream. Positive means the clap happens later in B (i.e. B started first).

The pipeline is written as if audio were arriving live:

    source (FFmpegFileSource) -> RollingBuffer -> ClapDetector -> match_claps

Each source is read in small chunks in lockstep. Anything with the same
read(sample_count) / close() interface as FFmpegFileSource (e.g. a microphone or network
stream) can replace it without touching the detection code.

Dependencies: numpy and the ffmpeg binary.
"""

import argparse
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

# Both recordings are resampled to this rate (Hz) so their sample positions are comparable
SAMPLE_RATE = 16_000


class ClapNotFoundError(RuntimeError):
    """
    Raised when the streams end without a matching clap in both.
    """


# --------------------------------------------------------------------------
# Audio source
# --------------------------------------------------------------------------

class FFmpegFileSource:
    """
    Decode a video or audio file to mono with ffmpeg and serve it in chunks.

    A live source can replace this class if it has the same read(sample_count) and close() methods.
    """

    def __init__(self, file_path, sample_rate=SAMPLE_RATE):
        """
        Start ffmpeg in the background, streaming decoded audio through a pipe.

        Arguments:
        file_path: (str) video or audio file to decode
        sample_rate: (int) sample rate of the decoded audio in Hz
        """

        self.file_path = file_path
        self.sample_rate = sample_rate
        # -vn drops the video, -ac 1 mixes to mono, f32le is raw 32-bit float samples
        self._ffmpeg_process = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", file_path,
             "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def read(self, sample_count):
        """
        Read the next chunk of audio, waiting until it is available.

        Arguments:
        sample_count: (int) number of samples to read

        Return:
        (np.ndarray | None) up to n float32 samples, or None at the end of the file
        """

        # Each float32 sample is 4 bytes
        bytes_needed = sample_count * 4
        audio_bytes = bytearray()
        # A pipe can return less than requested, so keep reading until the chunk is full
        while len(audio_bytes) < bytes_needed:
            new_bytes = self._ffmpeg_process.stdout.read(bytes_needed - len(audio_bytes))
            if not new_bytes:
                break
            audio_bytes += new_bytes
        if not audio_bytes:
            self._check_exit()
            return None
        # Drop any incomplete sample at the very end
        complete_byte_count = len(audio_bytes) - len(audio_bytes) % 4
        return np.frombuffer(bytes(audio_bytes[:complete_byte_count]), dtype="<f4").copy()

    def _check_exit(self):
        """
        Raise an error if ffmpeg failed, so a bad file is not mistaken for a silent one.
        """

        exit_code = self._ffmpeg_process.wait()
        if exit_code != 0:
            error_message = self._ffmpeg_process.stderr.read().decode(errors="replace").strip()
            raise RuntimeError(f"ffmpeg could not decode {self.file_path!r}: {error_message}")

    def close(self):
        """
        Stop ffmpeg, which may still be decoding if a clap was matched early.
        """

        if self._ffmpeg_process.poll() is None:
            self._ffmpeg_process.kill()
        self._ffmpeg_process.wait()
        self._ffmpeg_process.stdout.close()
        self._ffmpeg_process.stderr.close()


# --------------------------------------------------------------------------
# Rolling buffer
# --------------------------------------------------------------------------

class RollingBuffer:
    """
    Hold the newest samples of a stream, discarding the oldest once full.

    Samples are addressed by absolute index, where 0 is the first sample of the
    stream, so index / sample_rate is always the time since the stream started.
    """

    def __init__(self, max_samples):
        """
        Arguments:
        max_samples: (int) maximum number of samples to keep
        """

        self.max_samples = max_samples
        self._samples = np.zeros(max_samples, dtype=np.float32)
        # Absolute index one past the newest sample
        self.end_index = 0

    @property
    def oldest_index(self):
        """
        Return the absolute index of the oldest sample still held.
        """

        return max(0, self.end_index - self.max_samples)

    def append(self, new_samples):
        """
        Add new samples to the end of the buffer.

        Arguments:
        new_samples: (np.ndarray) samples that directly follow the previous ones
        """

        new_samples = np.asarray(new_samples, dtype=np.float32)[-self.max_samples:]
        new_sample_count = len(new_samples)
        if new_sample_count == 0:
            return
        # Shift the old samples left so the newest always sit at the right edge
        if new_sample_count < self.max_samples:
            self._samples[:-new_sample_count] = self._samples[new_sample_count:]
        self._samples[-new_sample_count:] = new_samples
        self.end_index += new_sample_count

    def get(self, range_start, range_end):
        """
        Copy a range of samples, filling any part outside the buffer with zeros.

        Arguments:
        range_start: (int) absolute index of the first sample
        range_end: (int) absolute index one past the last sample

        Return:
        (np.ndarray) array of range_end - range_start float32 samples
        """

        requested_samples = np.zeros(range_end - range_start, dtype=np.float32)
        available_start = max(range_start, self.oldest_index)
        available_end = min(range_end, self.end_index)

        # Fill array with data
        if available_end > available_start:
            # Absolute index i is stored at _samples[storage_shift + i]
            storage_shift = self.max_samples - self.end_index
            requested_samples[available_start - range_start:available_end - range_start] = (
                self._samples[storage_shift + available_start:storage_shift + available_end]
            )
        return requested_samples


# --------------------------------------------------------------------------
# Clap detection
# --------------------------------------------------------------------------

@dataclass
class Candidate:
    """
    A possible clap, with its own copy of the surrounding audio.
    """

    # Absolute sample index of the peak
    peak_index: int
    # Absolute amplitude at the peak (1 = full scale)
    peak_amplitude: float
    # How many times louder the peak is than the noise floor
    peak_to_noise_ratio: float
    # Audio centered on the peak
    audio_window: np.ndarray


def noise_floor(audio_buffer):
    """
    Estimate the background noise level of the buffered audio.

    Uses the median because a short clap barely moves it, unlike the mean.

    Arguments:
    audio_buffer: (RollingBuffer) recent audio of one stream

    Return:
    (float) estimated standard deviation of the noise, never below 1e-6
    """

    # Every 4th sample is enough for the estimate and is faster
    amplitudes = np.abs(audio_buffer.get(audio_buffer.oldest_index, audio_buffer.end_index)[::4])
    if len(amplitudes) == 0:
        return 1e-6
    # For Gaussian noise the median of |x| is 0.6745 standard deviations.
    # The 1e-6 minimum avoids dividing by zero on pure silence.
    return max(float(np.median(amplitudes)) / 0.6745, 1e-6)


class ClapDetector:
    """
    Find loud peaks in one stream that stand out from the background noise.

    Accepted peaks are saved as candidates, so they remain available after the
    rolling buffer has discarded the original audio.
    """

    def __init__(self, sample_rate, window_seconds, min_peak_to_noise_ratio,
                 min_peak_amplitude, max_candidates=20):
        """
        Arguments:
        sample_rate: (int) sample rate in Hz
        window_seconds: (float) length in seconds of the audio saved around each peak
        min_peak_to_noise_ratio: (float) how many times the noise floor a peak must reach
        min_peak_amplitude: (float) minimum peak amplitude, as a fraction of full scale
        max_candidates: (int) number of most recent candidates to keep
        """

        # Samples on each side of a peak
        self.half_window_samples = int(round(window_seconds * sample_rate / 2))
        self.min_peak_to_noise_ratio = min_peak_to_noise_ratio
        self.min_peak_amplitude = min_peak_amplitude
        self.max_candidates = max_candidates
        self.candidates = []
        # Absolute index up to which audio has already been checked
        self._scanned_until_index = 0

    def scan(self, audio_buffer):
        """
        Check the audio that has not been scanned yet for a clap.

        Arguments:
        audio_buffer: (RollingBuffer) recent audio of the stream

        Return:
        (Candidate | None) the new candidate, or None if nothing stood out
        """

        # Stay half a window behind the newest audio so the sound after a peak has already arrived
        scan_end = audio_buffer.end_index - self.half_window_samples
        scan_start = max(self._scanned_until_index, audio_buffer.oldest_index)
        if scan_end <= scan_start:
            return None
        self._scanned_until_index = scan_end

        # Loudest sample in the new audio
        amplitudes = np.abs(audio_buffer.get(scan_start, scan_end))
        peak_index = scan_start + int(np.argmax(amplitudes))
        peak_amplitude = float(amplitudes[peak_index - scan_start])
        if peak_amplitude < self.min_peak_amplitude:
            return None

        # It must clearly stand out from the background
        noise_level = noise_floor(audio_buffer)
        if peak_amplitude < self.min_peak_to_noise_ratio * noise_level:
            return None

        # It must be the loudest sample within half a window on each side. This rejects
        # the rising edge of a clap that is split across two scans.
        window_start = peak_index - self.half_window_samples
        window_end = peak_index + self.half_window_samples
        if np.abs(audio_buffer.get(window_start, window_end + 1)).max() > peak_amplitude:
            return None

        candidate = Candidate(peak_index, peak_amplitude, peak_amplitude / noise_level,
                              audio_buffer.get(window_start, window_end))
        self.candidates.append(candidate)
        # Keep only the most recent candidates
        del self.candidates[:-self.max_candidates]
        return candidate


def match_claps(candidate_a, candidate_b, sample_rate):
    """
    Compare two candidates by cross-correlating their windows with an FFT.

    The loudest sample may be a different instant of the clap on each device, so
    the lag that best aligns the windows corrects the difference in peak positions.

    Arguments:
    candidate_a: (Candidate) clap candidate from recording A
    candidate_b: (Candidate) clap candidate from recording B
    sample_rate: (int) sample rate in Hz

    Return:
    (tuple[float, float]) match score from 0 to 1, and clap time in B minus clap time in A in seconds
    """

    window_a = candidate_a.audio_window.astype(np.float64)
    window_b = candidate_b.audio_window.astype(np.float64)
    # Dividing by the window energies makes the score independent of recording volume
    normalization = np.linalg.norm(window_a) * np.linalg.norm(window_b)
    if normalization == 0:
        return 0.0, 0.0

    # Pad to a power of two that fits both windows, so the correlation does not wrap around
    fft_size = 1 << (len(window_a) + len(window_b) - 1).bit_length()
    spectrum_a = np.fft.rfft(window_a, fft_size)
    spectrum_b = np.fft.rfft(window_b, fft_size)
    correlation = np.fft.irfft(spectrum_b * np.conj(spectrum_a), fft_size)
    # The absolute value lets a microphone with inverted polarity still match
    correlation = np.abs(correlation) / normalization
    best_position = int(np.argmax(correlation))
    match_score = float(correlation[best_position])

    # Fit a parabola through the peak and its neighbors to get a fraction of a sample
    score_before = correlation[best_position - 1]
    score_at_peak = correlation[best_position]
    score_after = correlation[(best_position + 1) % fft_size]
    curvature = score_before - 2 * score_at_peak + score_after
    lag_fraction = 0.5 * (score_before - score_after) / curvature if curvature != 0 else 0.0
    # The second half of the FFT output holds the negative lags
    whole_lag = best_position if best_position < fft_size // 2 else best_position - fft_size
    lag_samples = whole_lag + lag_fraction

    # Difference in peak positions, corrected by the lag between the windows
    return match_score, (candidate_b.peak_index - candidate_a.peak_index + lag_samples) / sample_rate


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def find_offset(source_a, source_b, sample_rate=SAMPLE_RATE, chunk_seconds=0.1,
                buffer_seconds=30.0, window_seconds=0.5,
                min_peak_to_noise_ratio=10.0, min_peak_amplitude=0.05,
                min_correlation=0.4, verbose=True):
    """
    Read both sources chunk by chunk until the same clap is found in each.

    Raises ClapNotFoundError if both sources end without a match. The sources are always closed.

    Arguments:
    source_a: (FFmpegFileSource) audio source for recording A, or any object with read(sample_count) and close()
    source_b: (FFmpegFileSource) audio source for recording B, or any object with read(sample_count) and close()
    sample_rate: (int) sample rate of both sources in Hz
    chunk_seconds: (float) seconds of audio read from each source at a time
    buffer_seconds: (float) seconds of recent audio kept per stream
    window_seconds: (float) seconds of audio compared around each clap
    min_peak_to_noise_ratio: (float) how many times the noise floor a clap must reach
    min_peak_amplitude: (float) minimum clap amplitude, as a fraction of full scale
    min_correlation: (float) minimum match score to accept a pair of claps
    verbose: (bool) whether to print progress to stderr

    Return:
    (float) clap time in B minus clap time in A in seconds
    """

    def log(message):
        # stderr keeps progress separate from the result on stdout
        if verbose:
            print(message, file=sys.stderr)

    chunk_samples = max(1, int(round(chunk_seconds * sample_rate)))
    stream_names = ("A", "B")
    sources = (source_a, source_b)
    buffers = [RollingBuffer(int(buffer_seconds * sample_rate)) for _ in stream_names]
    detectors = [
        ClapDetector(sample_rate, window_seconds, min_peak_to_noise_ratio, min_peak_amplitude)
        for _ in stream_names
    ]
    stream_ended = [False, False]
    # Pairs already compared, so each is only correlated once
    compared_pairs = set()
    best_rejected_score = None

    try:
        while not all(stream_ended):
            # Advance both streams by one chunk (0 = A, 1 = B)
            for stream_index in range(2):
                if stream_ended[stream_index]:
                    continue
                new_audio = sources[stream_index].read(chunk_samples)
                if new_audio is None:
                    stream_ended[stream_index] = True
                    # The scan stays half a window behind, so pad with silence to let it reach the end
                    silence = np.zeros(detectors[stream_index].half_window_samples, np.float32)
                    buffers[stream_index].append(silence)
                else:
                    buffers[stream_index].append(new_audio)
                candidate = detectors[stream_index].scan(buffers[stream_index])
                if candidate:
                    log(f"clap candidate in {stream_names[stream_index]} "
                        f"at {candidate.peak_index / sample_rate:.3f} s "
                        f"(peak {candidate.peak_amplitude:.3f}, {candidate.peak_to_noise_ratio:.1f}x noise)")

            # Compare every new pair of candidates and lock the first good match
            for candidate_a in detectors[0].candidates:
                for candidate_b in detectors[1].candidates:
                    pair_key = (candidate_a.peak_index, candidate_b.peak_index)
                    if pair_key in compared_pairs:
                        continue
                    compared_pairs.add(pair_key)
                    match_score, offset_seconds = match_claps(candidate_a, candidate_b, sample_rate)
                    if match_score >= min_correlation:
                        log(f"locked: A {candidate_a.peak_index / sample_rate:.3f} s, "
                            f"B {candidate_b.peak_index / sample_rate:.3f} s, "
                            f"correlation {match_score:.2f}")
                        return offset_seconds
                    log(f"rejected pair A {candidate_a.peak_index / sample_rate:.3f} s / "
                        f"B {candidate_b.peak_index / sample_rate:.3f} s: "
                        f"correlation {match_score:.2f} < {min_correlation}")
                    best_rejected_score = max(best_rejected_score or 0.0, match_score)
    finally:
        for source in sources:
            source.close()

    # No match: report whether a clap was missing or the claps did not match
    streams_without_clap = [
        stream_name for stream_name, detector in zip(stream_names, detectors)
        if not detector.candidates
    ]
    if streams_without_clap:
        raise ClapNotFoundError(
            f"no clap found in recording {' or '.join(streams_without_clap)} before the end of the "
            f"file (try lowering --peak-ratio or --min-peak)")
    raise ClapNotFoundError(
        f"claps were found in both recordings but none matched (best correlation "
        f"{best_rejected_score:.2f} < {min_correlation}; try lowering --min-corr)")


def find_offset_files(file_path_a, file_path_b, sample_rate=SAMPLE_RATE, **find_offset_options):
    """
    Find the clap offset between two files.

    Arguments:
    file_path_a: (str) file path of recording A
    file_path_b: (str) file path of recording B
    sample_rate: (int) sample rate to decode both files to in Hz
    find_offset_options: any other keyword arguments of find_offset

    Return:
    (float) clap time in B minus clap time in A in seconds
    """

    return find_offset(FFmpegFileSource(file_path_a, sample_rate),
                       FFmpegFileSource(file_path_b, sample_rate),
                       sample_rate=sample_rate, **find_offset_options)


def main(argv=None):
    """
    Parse the command line, then print and return the offset. Exits with code 1 on an error.

    Arguments:
    argv: (list[str] | None) command line arguments, or None to use sys.argv

    Return:
    (float) clap time in B minus clap time in A in seconds
    """

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("a", help="recording A (video or audio file)")
    parser.add_argument("b", help="recording B (video or audio file)")
    parser.add_argument("--chunk", type=float, default=0.1, help="chunk size in seconds (default 0.1)")
    parser.add_argument("--buffer", type=float, default=30.0, help="rolling buffer per stream in seconds (default 30)")
    parser.add_argument("--window", type=float, default=0.5, help="correlation window around a clap in seconds (default 0.5)")
    parser.add_argument("--peak-ratio", type=float, default=10.0,
                   help="clap peak must be this many times the noise floor (default 10)")
    parser.add_argument("--min-peak", type=float, default=0.05,
                   help="minimum clap peak, as a fraction of full scale (default 0.05)")
    parser.add_argument("--min-corr", type=float, default=0.4,
                   help="minimum normalised cross-correlation to accept a match (default 0.4)")
    args = parser.parse_args(argv)

    try:
        offset_seconds = find_offset_files(
            args.a, args.b, chunk_seconds=args.chunk, buffer_seconds=args.buffer,
            window_seconds=args.window, min_peak_to_noise_ratio=args.peak_ratio,
            min_peak_amplitude=args.min_peak, min_correlation=args.min_corr)
    except ClapNotFoundError as error:
        sys.exit(f"Error: {error}")
    except FileNotFoundError:
        sys.exit("Error: ffmpeg was not found on PATH")
    except RuntimeError as error:
        sys.exit(f"Error: {error}")

    print(f"Offset (B - A): {offset_seconds:+.4f} s  ({offset_seconds * 1000:+.1f} ms)")
    return offset_seconds


if __name__ == "__main__":
    main()
