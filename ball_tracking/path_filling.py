"""
Estimate where the ball was between known positions.
Between hits and bounces the ball only follows gravity, so the path should need as few and as small
other changes of speed as possible. Where one camera still sees the ball, the path must also stay
close to that camera's line of sight, which leaves only the distance from the camera to estimate.
Both rules allow a few large exceptions: hits and bounces, and detections that are not the ball.
"""

import numpy as np

from ball_tracking.geometry import MAX_BALL_HEIGHT_M
from camera_setup.calibrate_cameras import COURT_LENGTH, COURT_WIDTH

GRAVITY = np.array([0.0, 0.0, -9.81])  # metres per second squared

# Solve the path 15 times, trusting rules less where the last path broke them, so hits stay sharp and wrong detections are ignored.
SOLVE_COUNT = 15

# Departures from free flight and from a line of sight below this, in metres, are treated as noise
NOISE_M = 0.01

# Trust in a sight line drops with distance; 1.5 resists wrong detections much better than 1.
SIGHT_LINE_WEIGHT_POWER = 1.5


def fill_path(
    times: np.ndarray,
    positions_before: np.ndarray,
    positions_after: np.ndarray,
    sight_lines: dict[int, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """
    Estimate the positions in a gap.

    Arguments:
    times: (np.ndarray) times of the positions before, the missing ones and those after, in seconds
    positions_before, positions_after: (np.ndarray) N x 3 known positions in court metres, at
        least one on each side
    sight_lines: (dict) index in times -> (origin, direction) from geometry.sight_line, for
        missing positions that one camera sees

    Return:
    (np.ndarray) M x 3 missing positions, inside the court
    """

    missing_start = len(positions_before)
    missing_end = len(times) - len(positions_after)

    # flight_matrix @ positions - fall is how far each position is from free flight between its
    # neighbours. Known positions move to the other side of the equation.
    flight_matrix, step_seconds = change_of_speed_matrix(times)
    fall = step_seconds[:, None] ** 2 * GRAVITY
    fall -= flight_matrix[:, :missing_start] @ positions_before
    fall -= flight_matrix[:, missing_end:] @ positions_after
    flight_matrix = flight_matrix[:, missing_start:missing_end]

    # Least squares equations for x, y and z of all missing positions together
    flight_weights = np.ones(len(flight_matrix))
    sight_weights = dict.fromkeys(sight_lines, 1.0)
    for _ in range(SOLVE_COUNT):
        weighted = flight_matrix.T * flight_weights
        matrix = np.kron(weighted @ flight_matrix, np.eye(3))
        target = (weighted @ fall).ravel()
        for index, (origin, direction) in sight_lines.items():
            first = 3 * (index - missing_start)
            block = slice(first, first + 3)
            # Removes the part along the line, so only the distance to the line counts
            across = np.eye(3) - np.outer(direction, direction)
            matrix[block, block] += sight_weights[index] * across
            target[block] += sight_weights[index] * across @ origin
        positions = np.linalg.solve(matrix, target).reshape(-1, 3)

        flight_weights = noise_weight(flight_matrix @ positions - fall)
        for index, (origin, direction) in sight_lines.items():
            departure = np.cross(positions[index - missing_start] - origin, direction)
            sight_weights[index] = (
                float(noise_weight(departure)) ** SIGHT_LINE_WEIGHT_POWER
            )

    return np.clip(positions, 0, [COURT_WIDTH, COURT_LENGTH, MAX_BALL_HEIGHT_M])


def noise_weight(departures: np.ndarray) -> np.ndarray | np.floating:
    """
    Find how much a departure still counts: 1 within the noise, and less the larger it is.

    Arguments:
    departures: (np.ndarray) one or more (x, y, z) departures in metres

    Return:
    (np.ndarray | np.floating) one weight for each, or a single number for one departure
    """

    return NOISE_M / np.maximum(np.linalg.norm(departures, axis=-1), NOISE_M)


def change_of_speed_matrix(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Make the matrix that turns positions into changes of speed, for uneven times.

    Arguments:
    times: (np.ndarray) N times in seconds

    Return:
    (tuple[np.ndarray, np.ndarray]) (N - 2) x N matrix, and the N - 2 step lengths in seconds. The
    matrix gives acceleration times the step length squared, which is in metres.
    """

    steps = np.diff(times)
    before, after = steps[:-1], steps[1:]
    middle = (before + after) / 2
    matrix = np.zeros((len(middle), len(times)))
    rows = np.arange(len(middle))
    matrix[rows, rows] = middle / before
    matrix[rows, rows + 1] = -middle / before - middle / after
    matrix[rows, rows + 2] = middle / after
    return matrix, middle
