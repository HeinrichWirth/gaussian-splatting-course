import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from static_training_data import (file_hash, linear_image, load_sfm_training_data,
                                  neighbor_scales, scaled_camera)


class TrainingData(unittest.TestCase):
    def test_resize_averages_light_and_scales_integer_centers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"contrast.png"
            pixels = np.zeros((2, 2, 3), dtype=np.uint8)
            pixels[:, 1] = 255
            Image.fromarray(pixels).save(path)
            linear, _ = linear_image(path, 1)
            np.testing.assert_allclose(linear, .5)
        intrinsic = dict(model="PINHOLE", image_size_px=[1000, 665],
                         K=[[600, 0, 499.5], [0, 600, 332], [0, 0, 1]])
        camera, size = scaled_camera(intrinsic, np.eye(3), [0, 0, 0], 100, .01)
        self.assertEqual(size, [100, 67])
        np.testing.assert_allclose(camera["intrinsics"], [60, 600*67/665, 49.5, 33])
        intrinsic["distortion"] = {"k1": .1}
        with self.assertRaisesRegex(ValueError, "Undistort"):
            scaled_camera(intrinsic, np.eye(3), [0, 0, 0], 100, .01)

    def test_neighbor_scale_is_rms_and_duplicate_is_not_a_neighbor(self):
        points = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [0, 0, 0]]
        self.assertAlmostEqual(neighbor_scales(points)[0], np.sqrt(14/3))
        self.assertAlmostEqual(neighbor_scales(points, factor=.5)[0], .5*np.sqrt(14/3))
        with self.assertRaises(ValueError):
            neighbor_scales([[1, 2, 3], [1, 2, 3]])

    def fixture(self, root):
        images = root/"images"
        images.mkdir()
        for name, value in [("a.png", 70), ("b.png", 110), ("c.png", 150)]:
            Image.fromarray(np.full((4, 6, 3), value, dtype=np.uint8)).save(images/name)
        source = dict(format="gs-course-sfm-v1", fingerprint="source-A",
                      conventions=dict(camera_axes="x right, y down, z forward", pixel_centers="integer coordinates"),
                      cameras=[dict(id=1, model="PINHOLE", image_size_px=[6, 4], K=[[5, 0, 2.5], [0, 5, 1.5], [0, 0, 1]])],
                      views=[dict(id=i, name=name, camera_id=1, world_to_camera={"R":np.eye(3).tolist()},
                                  camera_to_world={"C":[.2*i, 0, 0]}) for i, name in enumerate(["a.png", "b.png"])],
                      points=[dict(id=i, xyz=[i*.3, 0, 3+i*.2], rgb=[80, 120, 150],
                                   observations=[dict(view_id=0,xy=[2,1]),dict(view_id=1,xy=[2,1])]) for i in range(4)],
                      inputs=dict(images=[dict(name=name, sha256=file_hash(images/name)) for name in ["a.png", "b.png", "c.png"]]))
        report = dict(fingerprint="source-A", evaluation=[dict(name="c.png", status="evaluated", world_to_camera={"R":np.eye(3).tolist(), "t":[0, -.2, 0]})])
        (root/"scene.json").write_text(json.dumps(source))
        (root/"report.json").write_text(json.dumps(report))
        return source

    def test_split_pose_fingerprint_and_changed_photograph(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            kwargs = dict(report_path=root/"report.json", validation_names=["b.png"], width=4, max_points=3)
            data = load_sfm_training_data(root/"scene.json", root/"images", **kwargs)
            self.assertEqual([f["split"] for f in data.frames], ["train", "validation", "test"])
            np.testing.assert_allclose(data.split("test")[0]["camera"]["center"], [0, .2, 0])
            self.assertEqual(len(data.initial_scene["splats"]), 3)
            from camera_math import srgb_to_linear
            np.testing.assert_allclose(data.initial_scene["splats"][0]["color_linear"], srgb_to_linear(70/255), atol=1e-8)
            repeat = load_sfm_training_data(root/"scene.json", root/"images", **kwargs)
            self.assertEqual(data.fingerprint, repeat.fingerprint)
            different = load_sfm_training_data(root/"scene.json", root/"images", **{**kwargs, "width":5})
            self.assertNotEqual(data.fingerprint, different.fingerprint)
            Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(root/"images/a.png")
            with self.assertRaisesRegex(ValueError, "Image bytes differ"):
                load_sfm_training_data(root/"scene.json", root/"images", **kwargs)

    def test_no_empty_training_split_or_wrong_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            with self.assertRaisesRegex(ValueError, "leave training"):
                load_sfm_training_data(root/"scene.json", root/"images", validation_names=["a.png", "b.png"])
            report = json.loads((root/"report.json").read_text())
            report["fingerprint"] = "other-capture"
            (root/"report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "fingerprints"):
                load_sfm_training_data(root/"scene.json", root/"images", report_path=root/"report.json")

    def test_validation_rgb_and_aggregated_point_color_cannot_seed_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = self.fixture(root)
            kwargs = dict(validation_names=["b.png"], width=4, max_points=3)
            before = load_sfm_training_data(root/"scene.json", root/"images", **kwargs)
            Image.fromarray(np.full((4, 6, 3), 255, dtype=np.uint8)).save(root/"images/b.png")
            source["inputs"]["images"][1]["sha256"] = file_hash(root/"images/b.png")
            for point in source["points"]:
                point["rgb"] = [255, 0, 0]
            (root/"scene.json").write_text(json.dumps(source))
            after = load_sfm_training_data(root/"scene.json", root/"images", **kwargs)
            self.assertEqual(before.initial_scene, after.initial_scene)
            self.assertNotEqual(before.fingerprint, after.fingerprint)


if __name__ == "__main__":
    unittest.main()
