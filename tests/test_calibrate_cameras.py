"""Tests for camera_setup/calibrate_cameras.py. Run with:  uv run -m unittest tests/test_calibrate_cameras.py"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from camera_setup.calibrate_cameras import (
    CalibrationError,
    PointPicker,
    calibrate_view,
    check_fit,
    court_points,
    draw_court_guide,
    main,
    project,
)

IMAGE_WIDTH, IMAGE_HEIGHT = 1920, 1080
FOCAL_LENGTH = 1000.0
# The back corners are outside this camera's view
VISIBLE_POINTS = [name for name in court_points() if "back_corner" not in name]
CAMERA_POSITION = np.array([3.2, -2.0, 3.5])  # behind the back wall, above the floor


def synthetic_clicks(names):
    """Project the named court points through a known camera, looking at the front wall."""
    forward = np.array([3.2, 7.0, 1.0]) - CAMERA_POSITION
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.array([right, np.cross(forward, right), forward])
    k = np.array(
        [
            [FOCAL_LENGTH, 0, (IMAGE_WIDTH - 1) / 2],
            [0, FOCAL_LENGTH, (IMAGE_HEIGHT - 1) / 2],
            [0, 0, 1],
        ]
    )
    world = np.array([court_points()[name][1] for name in names])
    return dict(zip(names, project(world, k, rotation, -rotation @ CAMERA_POSITION)))


def add_click_noise(clicks, noise_px, seed):
    """Move every click by normally distributed noise."""
    rng = np.random.default_rng(seed)
    return {name: pixel + rng.normal(0, noise_px, 2) for name, pixel in clicks.items()}


def run_calibration(clicks):
    """Calibrate and check the fit, without printing the results."""
    image = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), np.uint8)
    with contextlib.redirect_stdout(io.StringIO()):
        camera, result = calibrate_view(
            Path("camera.png"), image, clicks, court_points()
        )
    check_fit(camera, list(clicks), (IMAGE_WIDTH, IMAGE_HEIGHT))
    return result


class CalibrateViewTest(unittest.TestCase):
    def test_exact_clicks_recover_the_camera(self):
        result = run_calibration(synthetic_clicks(VISIBLE_POINTS))
        self.assertAlmostEqual(result["K"][0][0], FOCAL_LENGTH, delta=0.5)
        np.testing.assert_allclose(result["position_m"], CAMERA_POSITION, atol=0.005)

    def test_normal_click_noise_is_accepted(self):
        clicks = synthetic_clicks(VISIBLE_POINTS)
        for seed in range(10):
            with self.subTest(seed=seed):
                result = run_calibration(add_click_noise(clicks, 3, seed))
                np.testing.assert_allclose(
                    result["position_m"], CAMERA_POSITION, atol=0.3
                )

    def test_misplaced_click_is_rejected(self):
        clicks = synthetic_clicks(VISIBLE_POINTS)
        # At 80 px the RMS alone is within its limit, and at 400 px it is not
        for offset in (80, 400):
            moved = {**clicks, "left_tin": clicks["left_tin"] + [offset, 0]}
            with (
                self.subTest(offset=offset),
                self.assertRaisesRegex(
                    CalibrationError, "does not fit the labels.*worst point, left_tin"
                ),
            ):
                run_calibration(moved)

    def test_rejected_calibration_writes_the_overlay_but_no_json(self):
        clicks = synthetic_clicks(VISIBLE_POINTS)
        clicks["left_tin"] = clicks["left_tin"] + [400, 0]
        with tempfile.TemporaryDirectory() as folder:
            image_path = Path(folder) / "court.png"
            json_path = Path(folder) / "calibration.json"
            cv2.imwrite(
                str(image_path), np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), np.uint8)
            )
            with (
                mock.patch.object(PointPicker, "run", return_value=clicks),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(SystemExit, "does not fit the labels"),
            ):
                main([str(image_path), str(image_path), "--out", str(json_path)])
            self.assertTrue((Path(folder) / "calibration_a.jpg").is_file())
            self.assertFalse(json_path.exists())

    def test_poorly_spread_points_never_give_a_wrong_camera(self):
        # Three points on one line and three on the front wall do not fix the camera. Click
        # noise sometimes gets them past the DLT check, so the error limit must catch them.
        clicks = synthetic_clicks(
            [
                "left_short_line",
                "right_short_line",
                "t",
                "left_tin",
                "right_tin",
                "left_out_line",
            ]
        )
        messages = []
        for seed in range(60):
            with self.subTest(seed=seed):
                with self.assertRaises(CalibrationError) as caught:
                    run_calibration(add_click_noise(clicks, 3, seed))
                messages.append(str(caught.exception))
        self.assertTrue(
            any("does not fit the labels" in message for message in messages)
        )


class PointPickerTest(unittest.TestCase):
    """The labelling window, driven without opening it."""

    def setUp(self):
        # 4K, so the 1160 px wide view is smaller than the image
        self.image = np.full((2160, 3840, 3), 90, np.uint8)
        self.picker = PointPicker(self.image, court_points(), "test")

    def move(self, x, y):
        self.picker.on_mouse(cv2.EVENT_MOUSEMOVE, x, y)

    def click(self, x, y):
        self.picker.on_mouse(cv2.EVENT_LBUTTONDOWN, x, y)

    def magnifier(self):
        return self.picker.render()[:300, 1160:1460]

    def test_one_click_labels_the_point_in_image_pixels(self):
        self.move(600, 300)
        self.assertEqual(self.picker.clicks, {})
        self.click(600, 300)
        np.testing.assert_allclose(
            self.picker.clicks["left_back_corner"], (1987.4, 994.3), atol=0.1
        )
        self.click(10, 20)
        self.assertEqual(
            list(self.picker.clicks), ["left_back_corner", "left_short_line"]
        )

    def test_magnifier_follows_the_cursor_at_full_resolution(self):
        # Lines one pixel wide, which cross where a click at (600, 300) would label
        self.image[:, 1987] = self.image[994] = (0, 0, 255)
        self.move(200, 200)
        self.assertFalse((self.magnifier()[..., 2] > 200).any())
        self.move(600, 300)
        magnifier = self.magnifier()
        red = (magnifier[..., 2] > 200) & (magnifier[..., 1] < 60)
        # Measured away from the green cross in the middle
        self.assertAlmostEqual(np.nonzero(red[20])[0].mean(), 150, delta=1)
        self.assertAlmostEqual(np.nonzero(red[:, 20])[0].mean(), 150, delta=1)

    def test_the_cross_in_the_magnifier_covers_little_of_the_image(self):
        self.move(600, 300)
        magnifier = self.magnifier()
        self.assertEqual(magnifier[150, 150].tolist(), [0, 255, 0])
        rows, columns = np.nonzero((magnifier != 90).any(axis=2))
        self.assertLessEqual(max(np.ptp(rows), np.ptp(columns)), 24)

    def test_magnifier_works_at_the_corners_of_the_image(self):
        # Of the four quarters of the magnifier, only the one inside the image is not black
        quarters = [(100, 100), (200, 100), (100, 200), (200, 200)]
        for corner, inside in (
            ((0, 0), (200, 200)),
            ((1159, 0), (100, 200)),
            ((0, 651), (200, 100)),
            ((1159, 651), (100, 100)),
        ):
            with self.subTest(corner=corner):
                self.move(*corner)
                magnifier = self.magnifier()
                visible = [(x, y) for x, y in quarters if magnifier[y, x].any()]
                self.assertEqual(visible, [inside])
                self.assertEqual(magnifier[inside[1], inside[0]].tolist(), [90, 90, 90])

    def test_clicks_beside_and_below_the_image_are_ignored(self):
        self.move(50, 60)
        self.click(1300, 100)  # magnifier
        self.click(1300, 500)  # guide
        self.click(100, 700)  # caption
        self.assertEqual(self.picker.clicks, {})
        self.assertEqual(self.picker.cursor, (50, 60))

    def test_undo_and_skip(self):
        self.click(100, 100)
        self.picker.skip()
        self.click(300, 100)
        self.assertEqual(list(self.picker.clicks), ["left_back_corner", "left_tin"])
        self.picker.undo()
        self.picker.undo()
        self.assertEqual(self.picker.index, 1)
        self.assertEqual(list(self.picker.clicks), ["left_back_corner"])

    def test_clicks_after_the_last_point_are_ignored(self):
        for _ in range(20):
            self.click(100, 100)
        self.assertEqual(len(self.picker.clicks), 17)

    def test_label_is_drawn_around_the_clicked_spot_but_not_in_the_magnifier(self):
        self.click(600, 300)
        window = self.picker.render()
        rows, columns = np.nonzero((window[:652, :1160] == (0, 255, 0)).all(axis=2))
        self.assertLessEqual(columns.min(), 589)
        self.assertGreaterEqual(rows.max(), 311)
        self.assertEqual(window[300, 600].tolist(), [0, 255, 0])
        # Between the dot and the ring the image is still visible
        self.assertEqual(window[307, 600].tolist(), [90, 90, 90])
        self.assertEqual(self.magnifier()[200, 200].tolist(), [90, 90, 90])

    def guide(self):
        return self.picker.render()[300:650, 1160:1460]

    def test_guide_shows_the_point_to_click(self):
        yellow = (0, 255, 255)
        for name in court_points():
            with self.subTest(name=name):
                rows, columns = np.nonzero((self.guide() == yellow).all(axis=2))
                # The target is whole, and its middle is on the point
                x, y = self.picker.guide_pixels[name]
                self.assertAlmostEqual((columns.min() + columns.max()) / 2, x, delta=1)
                self.assertAlmostEqual((rows.min() + rows.max()) / 2, y, delta=1)
                self.assertGreaterEqual(np.ptp(columns), 24)
                self.assertGreaterEqual(np.ptp(rows), 24)
            self.click(100, 100)
        self.assertFalse((self.guide() == yellow).all(axis=2).any())

    def test_guide_marks_labelled_points_but_not_skipped_ones(self):
        self.click(100, 100)
        self.picker.skip()
        guide = self.guide()
        for name, is_green in (("left_back_corner", True), ("left_short_line", False)):
            x, y = (round(v) for v in self.picker.guide_pixels[name])
            self.assertEqual(guide[y, x].tolist() == [0, 255, 0], is_green)

    def test_guide_points_are_on_the_drawn_court(self):
        guide, pixels = self.picker.empty_guide, self.picker.guide_pixels
        floor, wall, tin = [125, 175, 215], [240, 240, 240], [150, 150, 150]
        # What is drawn a little above and below a spot just inside of each point
        for name, step_x, above, below in (
            ("left_back_corner", 8, floor, [45, 32, 24]),
            ("right_short_line", -8, floor, floor),
            ("left_tin", 8, wall, tin),
            ("right_service_line", -8, wall, wall),
            ("left_out_line", 8, [45, 32, 24], wall),
            ("t", 4, floor, floor),
        ):
            with self.subTest(name=name):
                x, y = (round(v) for v in pixels[name])
                self.assertEqual(guide[y - 4, x + step_x].tolist(), above)
                self.assertEqual(guide[y + 4, x + step_x].tolist(), below)
        # The red lines pass through the points themselves
        for name, step_x in (
            ("t", 0),
            ("left_box_back_inner", 0),
            ("right_box_front_inner", 0),
            ("left_box_back_wall", 8),
            ("right_box_back_wall", -8),
        ):
            x, y = (round(v) for v in pixels[name] + [step_x, 0])
            blue, _, red = (
                guide[y - 1 : y + 2, x - 1 : x + 2].reshape(-1, 3).astype(int).T
            )
            self.assertGreater((red - blue).max(), 110, name)

    def test_guide_uses_the_given_tin_height(self):
        guide, pixels = draw_court_guide(court_points(tin_height=1.0), (300, 350))
        x, y = (round(v) for v in pixels["left_tin"])
        self.assertEqual(guide[y - 4, x + 8].tolist(), [240, 240, 240])
        self.assertEqual(guide[y + 12, x + 8].tolist(), [150, 150, 150])

    def test_an_upright_image_fits_beside_the_magnifier(self):
        picker = PointPicker(
            np.full((3840, 2160, 3), 90, np.uint8), court_points(), "test"
        )
        self.assertEqual(picker.view_size, (405, 720))
        self.assertEqual(picker.render().shape, (780, 900, 3))
        picker.on_mouse(cv2.EVENT_LBUTTONDOWN, 200, 700)
        np.testing.assert_allclose(
            picker.clicks["left_back_corner"], (1068.8, 3735.5), atol=0.1
        )

    def test_an_image_smaller_than_the_magnifier_is_not_enlarged(self):
        picker = PointPicker(
            np.full((240, 320, 3), 90, np.uint8), court_points(), "test"
        )
        self.assertEqual(picker.render().shape, (710, 900, 3))
        picker.on_mouse(cv2.EVENT_LBUTTONDOWN, 10, 270)  # below the image
        self.assertEqual(picker.clicks, {})
        picker.on_mouse(cv2.EVENT_LBUTTONDOWN, 10, 20)
        self.assertEqual(picker.clicks["left_back_corner"], (10, 20))

    def test_the_number_of_a_label_is_never_cut_off(self):
        def green_pixels(x, y):
            view = np.zeros((652, 1160, 3), np.uint8)
            pixel_x, pixel_y = ((v + 0.5) / self.picker.scale - 0.5 for v in (x, y))
            self.picker.draw_label(view, 16, (pixel_x, pixel_y))
            return int((view == (0, 255, 0)).all(axis=2).sum())

        in_the_middle = green_pixels(600, 300)
        for x, y in ((600, 16), (1143, 300), (1143, 16), (1143, 635), (16, 16)):
            with self.subTest(x=x, y=y):
                self.assertAlmostEqual(green_pixels(x, y), in_the_middle, delta=5)


if __name__ == "__main__":
    unittest.main()
