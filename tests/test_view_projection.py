"""Synthetic camera tests: no models, image downloads, or GPU required."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from view_synthesizer import ViewSynthesizer


class ViewProjectionTests(unittest.TestCase):
    def setUp(self):
        self.synth = ViewSynthesizer()
        self.intrinsics = np.eye(3, dtype=np.float32)
        self.image = np.array([[[245, 30, 50], [20, 230, 60]]], dtype=np.uint8)

    def project(self, image, depths, extrinsic=None):
        height, width = image.shape[:2]
        if extrinsic is None:
            extrinsic = np.eye(4)
        return self.synth._generate_view_from_depth(
            image, np.asarray(depths, dtype=float), self.intrinsics,
            extrinsic, width, height,
        )

    def test_identity_projection_preserves_colors_and_depth(self):
        image, depth = self.project(self.image, [[2, 1]])
        np.testing.assert_array_equal(image, self.image)
        np.testing.assert_array_equal(depth, [[2, 1]])

    def test_behind_camera_points_are_not_rendered(self):
        transform = np.eye(4)
        transform[2, 3] = -3
        image, depth = self.project(self.image, [[2, 1]], transform)
        self.assertFalse(image.any())
        self.assertFalse(depth.any())

    def test_points_on_camera_plane_are_not_rendered(self):
        transform = np.eye(4)
        transform[2, 3] = -2
        image, depth = self.project(self.image, [[2, 0]], transform)
        self.assertFalse(image.any())
        self.assertFalse(depth.any())

    def test_invalid_source_depths_are_ignored_without_warnings(self):
        image = np.arange(15, dtype=np.uint8).reshape(1, 5, 3) + 40
        with np.errstate(all="raise"):
            actual, depth = self.project(image, [[np.inf, np.nan, -1, 0, 2]])
        expected = np.zeros_like(image)
        expected[0, 4] = image[0, 4]
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(depth, [[0, 0, 0, 0, 2]])

    def test_extremely_offscreen_projection_does_not_overflow(self):
        transform = np.eye(4)
        transform[0, 3] = 1e12
        with np.errstate(all="raise"):
            image, depth = self.project(self.image, [[2, 1]], transform)
        self.assertFalse(image.any())
        self.assertFalse(depth.any())

    def test_nearest_point_wins_occlusion(self):
        transform = np.eye(4)
        transform[2, 3] = 2
        image, depth = self.project(self.image, [[2, 1]], transform)
        np.testing.assert_array_equal(image[0, 0], self.image[0, 1])
        np.testing.assert_array_equal(depth, [[3, 0]])

    def test_no_holes_returns_valid_image(self):
        result = self.synth._post_process_view(self.image)
        np.testing.assert_array_equal(result, self.image)

    def test_generate_and_save_views_with_synthetic_depth(self):
        source = np.full((8, 8, 3), 135, dtype=np.uint8)
        depth_map = np.full((8, 8), 0.8, dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder:
            synth = ViewSynthesizer(output_dir=folder)
            data = synth.generate_synthetic_views(source, depth_map, num_views=4)
            self.assertEqual(len(data["views"]), 4)
            for view, depth in zip(data["views"], data["depths"]):
                self.assertEqual(view.shape, source.shape)
                self.assertEqual(depth.shape, depth_map.shape)
                self.assertTrue(np.isfinite(depth).all())
                self.assertTrue((depth >= 0).all())
            paths = synth.save_synthetic_views(data, folder, "synthetic")
            self.assertEqual(len(paths["view_paths"]), 4)
            for path in paths["view_paths"] + paths["depth_paths"] + [
                paths["collage_path"], paths["depth_collage_path"],
                paths["depth_collage_colored_path"],
            ]:
                self.assertGreater(Path(path).stat().st_size, 0)

    def test_hole_filling_keeps_shape_and_dtype(self):
        image = np.zeros((5, 5, 3), dtype=np.uint8)
        image[2, 2] = [200, 100, 50]
        result = self.synth._post_process_view(image)
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, image.dtype)
        self.assertTrue(result.any())


if __name__ == "__main__":
    unittest.main()
