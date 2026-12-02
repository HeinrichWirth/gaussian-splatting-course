"""Input isolation, coordinate conversions and published photographic evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from sfm_data import (DEFAULTS, _verify_stage, camera_from_calibration, connected_components,
                      document_hash, error_statistics, file_hash, image_inventory,
                      options_from_document, project_sfm, validate_capture_plan)
import sfm_data

ROOT = Path(__file__).resolve().parents[1]


class SfMInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.folder = Path(self.temp.name)
        for index in range(4):
            Image.new("RGB", (80, 60), (index*40, 80, 120)).save(self.folder/f"кадр-{index}.png")

    def tearDown(self):
        self.temp.cleanup()

    def test_split_is_explicit_and_preserves_original_names(self):
        opts = options_from_document({"held_out": ["кадр-3.png"]})
        files = image_inventory(self.folder, opts)
        self.assertEqual([v["role"] for v in files], ["reconstruction"]*3+["evaluation"])
        self.assertTrue(all(v["colmap_name"].isascii() for v in files))
        self.assertEqual(files[-1]["sha256"], file_hash(self.folder/"кадр-3.png"))

    def test_misspelled_split_does_not_leak_a_test_image(self):
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            image_inventory(self.folder, options_from_document({"held_out": ["missing.png"]}))
        with self.assertRaisesRegex(ValueError, "both"):
            options_from_document({"held_out": ["x"], "excluded": ["x"]})

    def test_unknown_or_invalid_setting_is_rejected(self):
        self.assertEqual(options_from_document()["min_registered_fraction"], 1.0)
        for config in ({"num_thread": 4}, {"matching_ratio": 0}, {"threads": True},
                       {"max_image_size": -1}, {"seed": -1}, {"init_min_angle_deg": 90}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                options_from_document(config)

    def test_shared_camera_rejects_silent_resize(self):
        Image.new("RGB", (100, 80)).save(self.folder/"кадр-3.png")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            image_inventory(self.folder, options_from_document())
        self.assertEqual(len(image_inventory(self.folder, options_from_document({"shared_camera": False}))), 4)

    def test_too_few_training_frames_rejected(self):
        with self.assertRaisesRegex(ValueError, "three"):
            image_inventory(self.folder, options_from_document({"held_out": ["кадр-2.png", "кадр-3.png"]}))

    def test_cache_detects_file_mutation(self):
        name = "кадр-0.png"
        stage = {"artifacts": {name: file_hash(self.folder/name)}}
        _verify_stage(self.folder, stage)
        (self.folder/name).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            _verify_stage(self.folder, stage)

    def test_calibration_origin_shift_and_mismatch(self):
        calibration = {"format": "gs-course-calibration-v1", "image_size_px": [80, 60],
                       "conventions": {"pixel_centers": "integer coordinates"},
                       "camera": {"K": [[100, 0, 39.5], [0, 110, 29.5], [0, 0, 1]],
                                  "distortion": dict(k1=.1, k2=.01, p1=.001, p2=.002, k3=.0001)}}
        inventory = image_inventory(self.folder, options_from_document())
        model, params = camera_from_calibration(calibration, inventory)
        self.assertEqual(model, "FULL_OPENCV")
        np.testing.assert_allclose(params, [100, 110, 40, 30, .1, .01, .001, .002, .0001, 0, 0, 0])
        calibration["image_size_px"] = [160, 120]
        with self.assertRaisesRegex(ValueError, "dimensions"):
            camera_from_calibration(calibration, inventory)

    def test_capture_plan_not_misrepresented_as_measurements(self):
        result = validate_capture_plan({"format": "gs-course-capture-plan-v1", "status": "planned", "observations": []})
        self.assertFalse(result["used_as_measurements"])
        self.assertEqual(result["status"], "planned")

    def test_components_include_isolated_images(self):
        self.assertEqual(connected_components(["a", "b", "c", "d"], [("b", "a"), ("b", "c")]), [["a", "b", "c"], ["d"]])

    def test_rms_means_2d_distance_not_coordinate_rms(self):
        self.assertAlmostEqual(error_statistics([5, 0])["rms_px"], np.sqrt(12.5))
        self.assertIsNone(error_statistics([])["rms_px"])

    def test_unrelated_held_out_frame_reports_no_matches_without_crashing(self):
        class Database:
            @staticmethod
            def open(path): return Database()
            def update_camera(self, camera): pass
            def close(self): pass
            def read_all_images(self): return [SimpleNamespace(name='query.jpg', image_id=2)]
            def read_matches(self, query, reference): return np.empty((0, 2), dtype=int)
            def read_keypoints(self, image_id): return np.empty((0, 2))
        fake = SimpleNamespace(Database=Database, ImageReaderOptions=SimpleNamespace,
                               ImportedPairingOptions=SimpleNamespace, Device=SimpleNamespace(cpu='cpu'),
                               extract_features=lambda *args, **kwargs: None,
                               match_image_pairs=lambda *args, **kwargs: None)
        reconstruction = SimpleNamespace(cameras={1: SimpleNamespace(camera_id=1)},
                                         images={1: SimpleNamespace(name='train.jpg', image_id=1)})
        database = self.folder / 'database.db'
        database.write_bytes(b'test fixture')
        inventory = [{'name': 'query.jpg', 'colmap_name': 'query.jpg', 'role': 'evaluation'}]
        with patch.object(sfm_data, '_colmap', return_value=fake), \
             patch.object(sfm_data, '_extraction_options', return_value=SimpleNamespace()), \
             patch.object(sfm_data, '_matching_options', return_value=SimpleNamespace()):
            result = sfm_data._evaluation(reconstruction, database, self.folder, inventory, DEFAULTS)
        self.assertEqual(result[0]['status'], 'insufficient_matches')
        self.assertEqual(result[0]['pose_fit_count'], 0)
        self.assertEqual(result[0]['score_count'], 0)

    def test_brown_projection_and_pixel_origin(self):
        camera = {"K": [[100, 0, 39.5], [0, 110, 29.5], [0, 0, 1]],
                  "distortion": dict(k1=.1, k2=0, p1=0, p2=0, k3=0, k4=0, k5=0, k6=0)}
        view = {"world_to_camera": {"R": np.eye(3).tolist(), "t": [0, 0, 0]}}
        np.testing.assert_allclose(project_sfm(camera, view, [[1, 2, 10]]), [[49.55, 51.61]])
        with self.assertRaisesRegex(ValueError, "positive"):
            project_sfm(camera, view, [[1, 2, -10]])


class SfMPhotographicEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ROOT/"data"/"sfm-example"
        cls.manifest = json.loads((cls.data/"manifest.json").read_text(encoding="utf-8"))

    def test_shipped_photographs_have_matching_provenance_hashes(self):
        manifest = self.manifest
        self.assertEqual(manifest["source"]["license"], "CC-BY-4.0")
        self.assertFalse(manifest["source"]["poses_or_cloud_imported"])
        self.assertEqual(len(manifest["images"]), 21)
        for entry in manifest["images"]:
            self.assertEqual(file_hash(self.data/entry["path"]), entry["sha256"], entry["name"])

    def test_reference_is_a_full_reconstruction_with_heldout_excluded(self):
        scene = json.loads((self.data/"scene.json").read_text(encoding="utf-8"))
        report = json.loads((self.data/"report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["registered_images"], report["reconstruction_images"])
        self.assertGreaterEqual(len(scene["points"]), 500)
        self.assertNotIn("DSC_4040.jpg", {v["name"] for v in scene["views"]})
        self.assertFalse(report["input_poses_used"])
        self.assertFalse(report["input_cloud_used"])
        self.assertEqual(scene["nonpositive_depth_observations"], 0)
        cameras = {c["id"]: c for c in scene["cameras"]}
        views = {v["id"]: v for v in scene["views"]}
        errors = []
        used_features = set()
        for point in scene["points"]:
            self.assertGreaterEqual(len(point["observations"]), 2)
            self.assertGreaterEqual(len({o["view_id"] for o in point["observations"]}), 2)
            for observation in point["observations"]:
                feature = (observation["view_id"], observation["feature_id"])
                self.assertNotIn(feature, used_features)
                used_features.add(feature)
                view = views[observation["view_id"]]
                predicted = project_sfm(cameras[view["camera_id"]], view, [point["xyz"]])[0]
                np.testing.assert_allclose(predicted, observation["reprojection_xy"], atol=1e-7)
                residual = predicted-np.asarray(observation["xy"])
                np.testing.assert_allclose(residual, observation["residual_px"], atol=1e-7)
                errors.append(np.linalg.norm(residual))
        self.assertAlmostEqual(error_statistics(errors)["rms_px"], scene["reprojection"]["rms_px"], places=8)

    def test_holdout_evaluation_does_not_refit_the_cloud(self):
        report = json.loads((self.data/"report.json").read_text(encoding="utf-8"))
        self.assertEqual(len(report["evaluation"]), 1)
        item = report["evaluation"][0]
        self.assertEqual(item["name"], "DSC_4040.jpg")
        self.assertEqual(item["status"], "evaluated")
        self.assertFalse(item["cloud_updated"])
        self.assertFalse(item["intrinsics_updated"])
        self.assertGreaterEqual(item["score_count"], 4)
        self.assertEqual(item["score_count"], len(item["scoring_observations"]))
        fit_locations = {tuple(np.rint(np.asarray(v["xy"])+.5)) for v in item["pose_fit_observations"]}
        score_locations = {tuple(np.rint(np.asarray(v["xy"])+.5)) for v in item["scoring_observations"]}
        self.assertFalse(fit_locations & score_locations)
        self.assertEqual(len(fit_locations), item["pose_fit_count"])
        self.assertEqual(len(score_locations), item["score_count"])
        scene = json.loads((self.data/"scene.json").read_text(encoding="utf-8"))
        points = {point["id"]: point for point in scene["points"]}
        for observation in item["scoring_observations"]:
            predicted = project_sfm(scene["cameras"][0], item, [points[observation["point_id"]]["xyz"]])[0]
            error = np.linalg.norm(predicted-np.asarray(observation["xy"]))
            self.assertAlmostEqual(error, observation["error_px"], places=7)

    def test_missing_views_remain_visible_despite_low_residual(self):
        sparse = json.loads((self.data/"report-sparse.json").read_text(encoding="utf-8"))
        self.assertEqual(sparse["status"], "partial")
        self.assertLess(sparse["registered_images"], sparse["reconstruction_images"])
        self.assertEqual(len(sparse["unregistered"]), sparse["reconstruction_images"]-sparse["registered_images"])


if __name__ == "__main__":
    unittest.main()
