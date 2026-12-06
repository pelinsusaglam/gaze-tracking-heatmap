import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

import heatmap


def make_landmarks(overrides=None):
    """478 adet sahte MediaPipe yüz landmark'ı üretir."""
    pts = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]

    # Sol göz konturu ve iris (merkez x=0.35, y=0.40)
    pts[33] = SimpleNamespace(x=0.30, y=0.40, z=0.0)   # L_OUTER
    pts[133] = SimpleNamespace(x=0.40, y=0.40, z=0.0)  # L_INNER
    pts[160] = SimpleNamespace(x=0.33, y=0.38, z=0.0)
    pts[158] = SimpleNamespace(x=0.37, y=0.38, z=0.0)
    pts[153] = SimpleNamespace(x=0.37, y=0.42, z=0.0)
    pts[145] = SimpleNamespace(x=0.33, y=0.42, z=0.0)
    pts[468] = SimpleNamespace(x=0.35, y=0.40, z=0.0)  # LEFT_IRIS

    # Sağ göz konturu ve iris (merkez x=0.65, y=0.40)
    pts[362] = SimpleNamespace(x=0.60, y=0.40, z=0.0)  # R_INNER
    pts[263] = SimpleNamespace(x=0.70, y=0.40, z=0.0)  # R_OUTER
    pts[385] = SimpleNamespace(x=0.63, y=0.38, z=0.0)
    pts[387] = SimpleNamespace(x=0.67, y=0.38, z=0.0)
    pts[373] = SimpleNamespace(x=0.67, y=0.42, z=0.0)
    pts[380] = SimpleNamespace(x=0.63, y=0.42, z=0.0)
    pts[374] = SimpleNamespace(x=0.65, y=0.42, z=0.0)
    pts[473] = SimpleNamespace(x=0.65, y=0.40, z=0.0)  # RIGHT_IRIS

    if overrides:
        for idx, (x, y) in overrides.items():
            pts[idx] = SimpleNamespace(x=x, y=y, z=0.0)
    return pts


class TestHeatmapCore(unittest.TestCase):
    def test_get_head_pose_identity(self):
        mat = np.eye(4)
        pitch, yaw, roll = heatmap.get_head_pose(mat)
        self.assertAlmostEqual(pitch, 0.0, places=5)
        self.assertAlmostEqual(yaw, 0.0, places=5)
        self.assertAlmostEqual(roll, 0.0, places=5)

    def test_get_head_pose_yaw(self):
        angle_rad = np.radians(30.0)
        mat = np.eye(4)
        mat[0, 0] = np.cos(angle_rad)
        mat[0, 2] = np.sin(angle_rad)
        mat[2, 0] = -np.sin(angle_rad)
        mat[2, 2] = np.cos(angle_rad)
        pitch, yaw, roll = heatmap.get_head_pose(mat)
        self.assertAlmostEqual(yaw, 30.0, places=3)
        self.assertAlmostEqual(pitch, 0.0, places=3)
        self.assertAlmostEqual(roll, 0.0, places=3)

    def test_get_ear_open_vs_closed(self):
        open_lms = make_landmarks()
        open_ear = heatmap.get_ear(open_lms, 1000, 1000)
        self.assertGreater(open_ear, heatmap.EAR_THRESHOLD)

        closed_lms = make_landmarks({
            160: (0.33, 0.40), 145: (0.33, 0.40),
            158: (0.37, 0.40), 153: (0.37, 0.40),
            385: (0.63, 0.40), 380: (0.63, 0.40),
            387: (0.67, 0.40), 373: (0.67, 0.40),
        })
        closed_ear = heatmap.get_ear(closed_lms, 1000, 1000)
        self.assertLess(closed_ear, heatmap.EAR_THRESHOLD)

    def test_get_iris_ratios_centered(self):
        lms = make_landmarks()
        h, v = heatmap.get_iris_ratios(lms, 1280, 720)
        self.assertAlmostEqual(h, 0.5, places=5)
        self.assertAlmostEqual(v, 0.5, places=5)

    def test_get_iris_offset(self):
        lms_center = make_landmarks()
        l_off, r_off = heatmap.get_iris_offset(lms_center, 1000, 1000)
        self.assertAlmostEqual(l_off, 0.0, places=5)
        self.assertLess(r_off, 0.1)

        lms_shifted = make_landmarks({
            468: (0.42, 0.40),
            473: (0.72, 0.40),
        })
        l_off2, r_off2 = heatmap.get_iris_offset(lms_shifted, 1000, 1000)
        self.assertGreater(l_off2, heatmap.IRIS_OFFSET_THRESHOLD)
        self.assertGreater(r_off2, heatmap.IRIS_OFFSET_THRESHOLD)

    def test_check_attention(self):
        looking, reason = heatmap.check_attention(0.0, 0.0, 0.1, 0.1)
        self.assertTrue(looking)
        self.assertEqual(reason, "")

        looking, reason = heatmap.check_attention(0.0, 40.0, 0.1, 0.1)
        self.assertFalse(looking)
        self.assertIn("yaw", reason)

        looking, reason = heatmap.check_attention(-50.0, 0.0, 0.1, 0.1)
        self.assertFalse(looking)
        self.assertIn("pitch", reason)

        looking, reason = heatmap.check_attention(0.0, 0.0, 0.7, 0.7)
        self.assertFalse(looking)
        self.assertIn("Goz sapti", reason)

    def test_fit_model_and_ratio_to_screen(self):
        ratios = np.array([
            [0.2, 0.2],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.8, 0.8],
        ])
        screen = np.array([
            [200, 100],
            [1720, 100],
            [200, 980],
            [1720, 980],
        ])
        cx, cy = heatmap.fit_model(ratios, screen)
        x, y = heatmap.ratio_to_screen(0.5, 0.5, cx, cy, 1920, 1080)
        self.assertAlmostEqual(x, 960, delta=2)
        self.assertAlmostEqual(y, 540, delta=2)

        # Ekran dışına taşan oranlar kırpılmalı
        x_clip, y_clip = heatmap.ratio_to_screen(5.0, -5.0, cx, cy, 1920, 1080)
        self.assertEqual(x_clip, 1919)
        self.assertEqual(y_clip, 0)

    def test_monotonic_timestamp(self):
        ts = heatmap.MonotonicTimestamp()
        values = [ts.next_ms() for _ in range(20)]
        self.assertTrue(all(b > a for a, b in zip(values, values[1:])))

    def test_generate_heatmap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "out.png")
            self.assertFalse(heatmap.generate_heatmap([(10, 10)] * 5, 320, 240, output_path=out_path))
            self.assertFalse(os.path.exists(out_path))

            pts = [(160 + i, 120 + (i % 5)) for i in range(30)]
            self.assertTrue(heatmap.generate_heatmap(pts, 320, 240, output_path=out_path, sigma=10.0))
            self.assertTrue(os.path.exists(out_path))
            self.assertGreater(os.path.getsize(out_path), 1000)


if __name__ == "__main__":
    unittest.main()
