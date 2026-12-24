"""
Find the intrinsics and extrinsics of two cameras from hand-labelled squash court points.

Usage: uv run camera_setup/calibrate_cameras.py <camera A file> <camera B file>

Each file is a video or an image of the empty court. For each camera a window pops up
and asks for 17 points: the T, and these 8 on each side of the court:

    back corner      floor meets side wall and back wall
    short line       back edge of the mid-court line meets the side wall, on the floor
    tin              top edge of the tin, in the front corner
    service line     bottom edge of the service line, in the front corner
    out line         bottom edge of the front court out line, in the front corner
    service box      3 inside corners: front inner, back inner, and back at the side wall

Points that are out of view can be skipped.

Left and right are always as seen by a player facing the front wall.

Method, for each camera:
    1. DLT finds the 3x4 projection matrix, which is split into K, R and t.
    2. K is simplified to one focal length with the principal point at the image centre.
       A full K from a few hand clicks is too sensitive to click error to be useful.
    3. solvePnP finds R and t for that K. The focal length is then adjusted, solving PnP
       each time, to give the smallest reprojection error.

World frame, in metres and right-handed: the origin is the back-left floor corner, x points
to the right wall, y to the front wall and z up. A world point X maps to the camera as
R @ X + t. Lens distortion is not modelled.

Dependencies: numpy and opencv-python (the headless package may have no window support).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# Singles court dimensions in metres (World Squash specifications)
COURT_WIDTH = 6.40
COURT_LENGTH = 9.75
SHORT_LINE_Y = 4.26        # back wall to the back edge of the short line
SERVICE_BOX_SIZE = 1.60    # inside width and length of a service box
TIN_HEIGHT = 0.48          # floor to the top edge of the tin
SERVICE_LINE_HEIGHT = 1.78  # floor to the bottom edge of the service line
OUT_LINE_HEIGHT = 4.57     # floor to the bottom edge of the front wall out line

# DLT has 11 unknowns and each point gives 2 equations
MIN_POINTS = 6

# Largest accepted reprojection errors, as fractions of the longer image side (19 and 38 px at
# 1920). Careful clicks give a few pixels. The rest is room for lens distortion, which is not
# modelled. The RMS limit catches a wrong camera, and the point limit a single misplaced click,
# which the RMS averages away.
MAX_RMS_FRACTION = 0.01
MAX_POINT_FRACTION = 0.02

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class CalibrationError(RuntimeError):
    """
    Raised when a camera cannot be calibrated from the labelled points.
    """


def court_points(tin_height=TIN_HEIGHT):
    """
    Build the points to label, in the order they are asked for.

    Arguments:
    tin_height: (float) floor to the top edge of the tin in metres

    Return:
    (dict) point name -> (what to click, (x, y, z) in metres)
    """

    points = {}
    for side, x in (("left", 0.0), ("right", COURT_WIDTH)):
        label = side.upper()
        points[f"{side}_back_corner"] = (
            f"{label} back corner: floor meets side wall and back wall", (x, 0.0, 0.0))
        points[f"{side}_short_line"] = (
            f"{label} short line: its BACK edge meets the side wall", (x, SHORT_LINE_Y, 0.0))
        points[f"{side}_tin"] = (
            f"{label} front corner: TOP edge of the tin", (x, COURT_LENGTH, tin_height))
        points[f"{side}_service_line"] = (
            f"{label} front corner: BOTTOM edge of the service line",
            (x, COURT_LENGTH, SERVICE_LINE_HEIGHT))
        points[f"{side}_out_line"] = (
            f"{label} front corner: BOTTOM edge of the out line",
            (x, COURT_LENGTH, OUT_LINE_HEIGHT))

    # The box is 1.60 m square inside its lines, so its inside corners are the exact ones
    box_back_y = SHORT_LINE_Y - SERVICE_BOX_SIZE
    for side, x, box_x in (("left", 0.0, SERVICE_BOX_SIZE),
                           ("right", COURT_WIDTH, COURT_WIDTH - SERVICE_BOX_SIZE)):
        label = side.upper()
        points[f"{side}_box_front_inner"] = (
            f"{label} service box: INSIDE corner at the short line", (box_x, SHORT_LINE_Y, 0.0))
        points[f"{side}_box_back_inner"] = (
            f"{label} service box: INSIDE corner nearest the back wall and mid-court",
            (box_x, box_back_y, 0.0))
        points[f"{side}_box_back_wall"] = (
            f"{label} service box: INSIDE corner at the side wall, back line",
            (x, box_back_y, 0.0))
    points["t"] = ("T: middle of the half-court line, at the BACK edge of the short line",
                   (COURT_WIDTH / 2, SHORT_LINE_Y, 0.0))
    return points


def load_frame(file_path, time_seconds=0.0):
    """
    Read an image, or one frame of a video.

    Arguments:
    file_path: (Path) image or video file
    time_seconds: (float) which moment of a video to use

    Return:
    (np.ndarray) BGR image
    """

    if not file_path.is_file():
        raise CalibrationError(f"{file_path} not found")
    if file_path.suffix.lower() in IMAGE_SUFFIXES:
        image = cv2.imread(str(file_path))
    else:
        capture = cv2.VideoCapture(str(file_path))
        capture.set(cv2.CAP_PROP_POS_MSEC, time_seconds * 1000)
        image = capture.read()[1]
        capture.release()
    if image is None:
        raise CalibrationError(f"could not read a frame from {file_path}")
    return image


# --------------------------------------------------------------------------
# Manual labelling
# --------------------------------------------------------------------------

class PointPicker:
    """
    Popup window for labelling the court points in one image.

    Every point takes two clicks: a rough one that zooms in, then a precise one.
    """

    MAX_VIEW = (1280, 720)
    ZOOM = 6  # display pixels per image pixel in the zoomed view
    BANNER_HEIGHT = 60

    def __init__(self, image, points, title):
        """
        Arguments:
        image: (np.ndarray) BGR image to label
        points: (dict) output of court_points
        title: (str) window title
        """

        self.image = image
        self.points = points
        self.names = list(points)
        self.title = title
        self.clicks = {}   # point name -> (x, y) in image pixels
        self.index = 0     # which point is being asked for
        self.zoom_origin = None  # image pixel at the top left of the zoomed view
        height, width = image.shape[:2]
        self.scale = min(self.MAX_VIEW[0] / width, self.MAX_VIEW[1] / height, 1.0)
        self.view_size = (round(width * self.scale), round(height * self.scale))

    def on_mouse(self, event, x, y, flags=0, param=None):
        """
        Zoom in on the first click and store the point on the second.
        """

        y -= self.BANNER_HEIGHT
        inside = 0 <= x < self.view_size[0] and 0 <= y < self.view_size[1]
        if event != cv2.EVENT_LBUTTONDOWN or not inside or self.index >= len(self.names):
            return
        if self.zoom_origin is None:
            # Keep the clicked spot under the cursor, so little movement is needed
            self.zoom_origin = (round(x / self.scale - x / self.ZOOM),
                                round(y / self.scale - y / self.ZOOM))
        else:
            # Pixel centres are at whole numbers, as OpenCV expects
            self.clicks[self.names[self.index]] = (
                self.zoom_origin[0] + (x + 0.5) / self.ZOOM - 0.5,
                self.zoom_origin[1] + (y + 0.5) / self.ZOOM - 0.5)
            self.index += 1
            self.zoom_origin = None

    def skip(self):
        """
        Leave the current point unlabelled, for a point that is out of view.
        """

        if self.index < len(self.names):
            self.index += 1
            self.zoom_origin = None

    def undo(self):
        """
        Leave the zoomed view, or go back to the previous point if not zoomed in.
        """

        if self.zoom_origin is not None:
            self.zoom_origin = None
        elif self.index > 0:
            self.index -= 1
            self.clicks.pop(self.names[self.index], None)

    def render(self):
        """
        Draw the current view.

        Return:
        (np.ndarray) BGR image for the window
        """

        # Scale and shift from image pixels to view pixels
        scale, origin = self.scale, (0, 0)
        if self.zoom_origin is not None:
            scale, origin = self.ZOOM, self.zoom_origin
        shift = [scale * (0.5 - o) - 0.5 for o in origin]
        matrix = np.array([[scale, 0, shift[0]], [0, scale, shift[1]]], dtype=float)
        if self.zoom_origin is None:
            view = cv2.resize(self.image, self.view_size, interpolation=cv2.INTER_AREA)
        else:
            view = cv2.warpAffine(self.image, matrix, self.view_size, flags=cv2.INTER_LINEAR)

        for name, pixel in self.clicks.items():
            x, y = (round(v) for v in matrix @ (*pixel, 1))
            cv2.drawMarker(view, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
            cv2.putText(view, str(self.names.index(name) + 1), (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        if self.index >= len(self.names):
            prompt = "All done. Press ENTER to accept, or U to undo"
        else:
            step = "click precisely" if self.zoom_origin is not None else "click to zoom in"
            prompt = (f"{self.index + 1}/{len(self.names)}  "
                      f"{self.points[self.names[self.index]][0]}  ({step})")
        view = cv2.copyMakeBorder(view, self.BANNER_HEIGHT, 0, 0,
                                  max(0, 900 - view.shape[1]), cv2.BORDER_CONSTANT)
        cv2.putText(view, prompt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(view, "U: undo / zoom out    S: skip point not in view    Q: quit", (10, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        return view

    def run(self):
        """
        Show the window until every point is labelled or skipped, and accepted.

        Return:
        (dict) point name -> (x, y) in image pixels
        """

        cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(self.title, self.render())
        cv2.setMouseCallback(self.title, self.on_mouse)
        try:
            while True:
                cv2.imshow(self.title, self.render())
                key = cv2.waitKey(20) & 0xFF
                if key in (ord("u"), ord("U")):
                    self.undo()
                elif key in (ord("s"), ord("S")):
                    self.skip()
                elif key in (13, 10) and self.index >= len(self.names):
                    return self.clicks
                elif (key in (ord("q"), ord("Q"), 27)
                      or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1):
                    raise CalibrationError("labelling was cancelled")
        finally:
            cv2.destroyAllWindows()
            cv2.waitKey(1)


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def normalising_transform(points):
    """
    Build the transform that centres points on 0 with a mean distance of sqrt(dimensions).

    Arguments:
    points: (np.ndarray) N x D points

    Return:
    (np.ndarray) (D + 1) x (D + 1) matrix
    """

    dimensions = points.shape[1]
    centre = points.mean(axis=0)
    spread = np.linalg.norm(points - centre, axis=1).mean()
    if spread == 0:
        raise CalibrationError("all the labelled points are in the same place")
    scale = np.sqrt(dimensions) / spread
    transform = np.diag([scale] * dimensions + [1.0])
    transform[:dimensions, dimensions] = -scale * centre
    return transform


def solve_dlt(world, pixels):
    """
    Find the projection matrix with the normalised Direct Linear Transform.

    Arguments:
    world: (np.ndarray) N x 3 court points in metres
    pixels: (np.ndarray) N x 2 image points

    Return:
    (np.ndarray) 3 x 4 projection matrix, signed so that points in front have positive depth
    """

    if len(world) < MIN_POINTS:
        raise CalibrationError(f"DLT needs at least {MIN_POINTS} points, got {len(world)}")
    world_transform = normalising_transform(world)
    pixel_transform = normalising_transform(pixels)
    world_h = np.column_stack((world, np.ones(len(world)))) @ world_transform.T
    pixels_h = np.column_stack((pixels, np.ones(len(pixels)))) @ pixel_transform.T

    rows = []
    for point, (u, v, _) in zip(world_h, pixels_h):
        rows.append(np.concatenate((point, np.zeros(4), -u * point)))
        rows.append(np.concatenate((np.zeros(4), point, -v * point)))
    _, singular_values, vt = np.linalg.svd(np.array(rows))
    # A second near-zero singular value means more than one camera fits the points
    if singular_values[10] < 1e-3 * singular_values[0]:
        raise CalibrationError("the labelled points do not determine the camera: label more "
                               "points, on both the floor and the front wall")

    projection = np.linalg.inv(pixel_transform) @ vt[-1].reshape(3, 4) @ world_transform
    if np.linalg.det(projection[:, :3]) < 0:
        projection = -projection
    if np.any(np.column_stack((world, np.ones(len(world)))) @ projection[2] <= 0):
        raise CalibrationError("the points only fit a mirrored court: check that left and right "
                               "are as seen facing the front wall")
    return projection


def decompose_projection(projection):
    """
    Split a projection matrix into K [R | t] with an RQ decomposition.

    Arguments:
    projection: (np.ndarray) 3 x 4 projection matrix with a positive left determinant

    Return:
    (tuple) K (3 x 3, K[2, 2] = 1), R (3 x 3 rotation) and t (3,)
    """

    # RQ of M is QR of M with its rows reversed and transposed
    q, r = np.linalg.qr(projection[::-1, :3].T)
    k, rotation = r.T[::-1, ::-1], q.T[::-1]
    signs = np.diag(np.sign(np.diag(k)))
    k, rotation = k @ signs, signs @ rotation
    translation = np.linalg.solve(k, projection[:, 3])
    return k / k[2, 2], rotation, translation


def project(world, k, rotation, translation):
    """
    Project court points into the image.

    Arguments:
    world: (np.ndarray) N x 3 points in metres
    k, rotation, translation: camera parameters

    Return:
    (np.ndarray) N x 2 pixels
    """

    camera = (world @ rotation.T + translation) @ k.T
    return camera[:, :2] / camera[:, 2:]


def rms_error(world, pixels, k, rotation, translation):
    """
    Return the RMS distance in pixels between labelled and reprojected points.
    """

    residuals = project(world, k, rotation, translation) - pixels
    return float(np.sqrt((residuals ** 2).sum(axis=1).mean()))


def solve_pnp(world, pixels, k):
    """
    Find the camera pose for a known K.

    Return:
    (tuple) R (3 x 3) and t (3,), or None if no pose puts the court in front of the camera
    """

    found, rvec, tvec = cv2.solvePnP(world, pixels, k, None, flags=cv2.SOLVEPNP_SQPNP)
    if not found:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(world, pixels, k, None, rvec, tvec)
    rotation, translation = cv2.Rodrigues(rvec)[0], tvec.ravel()
    if np.any(world @ rotation[2] + translation[2] <= 0):
        return None
    return rotation, translation


def calibrate(world, pixels, image_size):
    """
    Find K, R and t of one camera with DLT followed by solvePnP.

    Arguments:
    world: (np.ndarray) N x 3 court points in metres
    pixels: (np.ndarray) N x 2 labelled image points
    image_size: (tuple) image width and height in pixels

    Return:
    (dict) K, R, t, rms_px, errors_px (one per point), and the unsimplified DLT result as
    dlt_K and dlt_rms_px
    """

    dlt_k, dlt_rotation, dlt_translation = decompose_projection(solve_dlt(world, pixels))
    width, height = image_size

    def intrinsics(focal):
        return np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.0]])

    def pnp_error(log_focal):
        k = intrinsics(np.exp(log_focal))
        pose = solve_pnp(world, pixels, k)
        return np.inf if pose is None else rms_error(world, pixels, k, *pose)

    # Search around the DLT focal length: a coarse sweep, then finer ones around the best value
    centre = np.log(np.sqrt(dlt_k[0, 0] * dlt_k[1, 1]))
    half_range = np.log(4)
    for _ in range(6):
        candidates = np.linspace(centre - half_range, centre + half_range, 41)
        centre = candidates[np.argmin([pnp_error(c) for c in candidates])]
        half_range /= 10

    k = intrinsics(np.exp(centre))
    pose = solve_pnp(world, pixels, k)
    if pose is None:
        raise CalibrationError("solvePnP found no valid pose: check the labelled points")
    return {
        "K": k, "R": pose[0], "t": pose[1],
        "rms_px": rms_error(world, pixels, k, *pose),
        "errors_px": np.linalg.norm(project(world, k, *pose) - pixels, axis=1),
        "dlt_K": dlt_k,
        "dlt_rms_px": rms_error(world, pixels, dlt_k, dlt_rotation, dlt_translation),
    }


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def draw_overlay(image, camera, clicks, points):
    """
    Draw the court through the solved camera (green) and the labelled points (red).

    Arguments:
    image: (np.ndarray) BGR image that was labelled
    camera: (dict) output of calibrate
    clicks: (dict) point name -> (x, y) in image pixels
    points: (dict) output of court_points

    Return:
    (np.ndarray) copy of the image with the drawing
    """

    w, l, s = COURT_WIDTH, COURT_LENGTH, SHORT_LINE_Y
    segments = [((0, 0, 0), (w, 0, 0)), ((0, 0, 0), (0, l, 0)), ((w, 0, 0), (w, l, 0)),
                ((0, s, 0), (w, s, 0)), ((w / 2, 0, 0), (w / 2, s, 0)),
                ((0, l, 0), (0, l, OUT_LINE_HEIGHT)), ((w, l, 0), (w, l, OUT_LINE_HEIGHT))]
    box_back_y = s - SERVICE_BOX_SIZE
    for wall_x, box_x in ((0, SERVICE_BOX_SIZE), (w, w - SERVICE_BOX_SIZE)):
        segments.append(((box_x, s, 0), (box_x, box_back_y, 0)))
        segments.append(((box_x, box_back_y, 0), (wall_x, box_back_y, 0)))
    tin_height = points["left_tin"][1][2]
    for height in (0, tin_height, SERVICE_LINE_HEIGHT, OUT_LINE_HEIGHT):
        segments.append(((0, l, height), (w, l, height)))

    overlay = image.copy()
    thickness = max(1, round(image.shape[1] / 1000))
    limit = 10 * max(image.shape[:2])
    for start, end in segments:
        # Draw in short pieces, leaving out any that are behind the camera or far off screen
        line = np.linspace(start, end, 50)
        depth = line @ camera["R"][2] + camera["t"][2]
        line = line[depth > 0.05]
        if len(line) < 2:
            continue
        pixels = project(line, camera["K"], camera["R"], camera["t"])
        for a, b in zip(pixels, pixels[1:]):
            if max(np.abs(a).max(), np.abs(b).max()) < limit:
                cv2.line(overlay, tuple(int(v) for v in a.round()),
                         tuple(int(v) for v in b.round()), (0, 255, 0), thickness, cv2.LINE_AA)
    for pixel in clicks.values():
        cv2.drawMarker(overlay, tuple(round(v) for v in pixel), (0, 0, 255),
                       cv2.MARKER_CROSS, 12 * thickness, thickness, cv2.LINE_AA)
    return overlay


def calibrate_view(file_path, image, clicks, points):
    """
    Calibrate one camera from its labels, print the result and pack it for the JSON file.

    Arguments:
    file_path: (Path) file the image came from
    image: (np.ndarray) labelled image
    clicks: (dict) point name -> (x, y) in image pixels
    points: (dict) output of court_points

    Return:
    (tuple) camera (output of calibrate) and its JSON-ready dict
    """

    names = list(clicks)
    world = np.array([points[name][1] for name in names], dtype=float).reshape(-1, 3)
    pixels = np.array([clicks[name] for name in names], dtype=float).reshape(-1, 2)
    height, width = image.shape[:2]
    camera = calibrate(world, pixels, (width, height))
    position = -camera["R"].T @ camera["t"]

    print(f"\n{file_path} ({width} x {height})")
    with np.printoptions(precision=4, suppress=True):
        print(f"K =\n{camera['K']}\nR =\n{camera['R']}\nt = {camera['t']}")
        print(f"camera position (m) = {position}")
    print(f"reprojection error: {camera['rms_px']:.2f} px RMS "
          f"(DLT alone: {camera['dlt_rms_px']:.2f} px)")
    for name, error in zip(names, camera["errors_px"]):
        print(f"  {name:20s} {error:6.2f} px")

    return camera, {
        "file": str(file_path),
        "image_size": [width, height],
        "K": camera["K"].tolist(),
        "R": camera["R"].tolist(),
        "t": camera["t"].tolist(),
        "position_m": position.tolist(),
        "rms_px": camera["rms_px"],
        "dlt_K": camera["dlt_K"].tolist(),
        "dlt_rms_px": camera["dlt_rms_px"],
        "labels_px": {name: list(pixel) for name, pixel in clicks.items()},
    }


def check_fit(camera, names, image_size):
    """
    Raise CalibrationError if the solved camera does not fit the labels.

    Arguments:
    camera: (dict) output of calibrate
    names: (list[str]) labelled point names, in the order they were given to calibrate
    image_size: (tuple) image width and height in pixels
    """

    max_rms = MAX_RMS_FRACTION * max(image_size)
    max_point_error = MAX_POINT_FRACTION * max(image_size)
    worst = int(np.argmax(camera["errors_px"]))
    worst_error = camera["errors_px"][worst]
    if camera["rms_px"] > max_rms or worst_error > max_point_error:
        raise CalibrationError(
            f"the camera does not fit the labels: {camera['rms_px']:.1f} px RMS (limit "
            f"{max_rms:.1f}), and {worst_error:.1f} px at the worst point, {names[worst]} (limit "
            f"{max_point_error:.1f}). Check the overlay for misplaced points, starting with that "
            "one, or label more points on both the floor and the front wall. Strong lens "
            "distortion can also cause this")


def main(argv=None):
    """
    Label and calibrate both cameras, then write the JSON file and the overlay images.

    Arguments:
    argv: (list[str] | None) command line arguments, or None to use sys.argv
    """

    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("a", type=Path, help="camera A (video or image of the empty court)")
    parser.add_argument("b", type=Path, help="camera B (video or image of the empty court)")
    parser.add_argument("--time", type=float, default=0.0,
                        help="moment of a video to label, in seconds (default 0)")
    parser.add_argument("--tin-height", type=float, default=TIN_HEIGHT,
                        help="top edge of the tin in metres (default 0.48; 0.43 on pro courts)")
    parser.add_argument("--out", type=Path, default=Path("out/calibration.json"),
                        help="JSON file to write (default out/calibration.json)")
    args = parser.parse_args(argv)

    points = court_points(args.tin_height)
    try:
        # Read both files first, so a bad path does not waste any labelling
        images = {name: load_frame(path, args.time)
                  for name, path in (("a", args.a), ("b", args.b))}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cameras = {}
        for name, path in (("a", args.a), ("b", args.b)):
            title = f"Camera {name.upper()} - {path.name}"
            clicks = PointPicker(images[name], points, title).run()
            camera, cameras[name] = calibrate_view(path, images[name], clicks, points)
            overlay_path = args.out.with_name(f"{args.out.stem}_{name}.jpg")
            cv2.imwrite(str(overlay_path), draw_overlay(images[name], camera, clicks, points))
            print(f"wrote {overlay_path}")
            # Checked after the overlay is written, because it helps to find a wrong label
            check_fit(camera, list(clicks), images[name].shape[1::-1])
            # Written after each camera, so a problem with B does not lose A
            args.out.write_text(json.dumps(cameras, indent=2))
    except CalibrationError as error:
        sys.exit(f"Error: {error}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
