"""Source integrity, independent reprojection and isolation of held-out data."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import calibration_data as calibration

DATA = calibration.DEFAULT_DATA
HAS_OPENCV = importlib.util.find_spec("cv2") is not None


def saved_observations():
    return json.loads((DATA / "observations.json").read_text(encoding="utf-8"))


class CalibrationDataTests(unittest.TestCase):
    def test_original_sources_and_frozen_partition(self):
        manifest = calibration.verify_assets()
        observations = saved_observations()
        self.assertEqual(manifest["source"]["commit"], "fe38fc608f6acb8b68953438a62305d8318f4fcd")
        self.assertEqual(manifest["source"]["license"], "Apache-2.0")
        expected = {"fit": [f"left{i:02}" for i in range(1, 10)],
                    "selection": ["left11", "left12"], "test": ["left13", "left14"]}
        for role, names in expected.items():
            self.assertEqual([v["id"] for v in observations["views"] if v["role"] == role], names)
            self.assertEqual([a["id"] for a in manifest["assets"] if a["role"] == role], names)
        self.assertTrue(all(v["found"] for v in observations["views"]))
        points = calibration.validate_observations(observations)
        self.assertEqual(points.shape, (54, 3))
        np.testing.assert_array_equal(points[0], [0, 0, 0])
        np.testing.assert_array_equal(points[9], [0, 1, 0])
        np.testing.assert_array_equal(points[-1], [8, 5, 0])
        self.assertFalse(manifest["board"]["metric_square_size_known"])
        self.assertEqual(observations["pose_indices"], [0, 4, 8, 18, 22, 26, 27, 31, 35, 45, 49, 53])
        self.assertEqual(len(observations["score_indices"]), 42)

    def test_saved_result_has_a_verifiable_input_chain(self):
        observations = saved_observations()
        result = calibration.read_calibration(DATA / "calibration.json")
        self.assertEqual(observations["manifest_content_sha256"], calibration.document_hash(calibration.load_manifest()))
        self.assertEqual(result["inputs"]["observations_content_sha256"], calibration.document_hash(observations))
        by_id = {a["id"]: a["sha256"] for a in calibration.load_manifest()["assets"]}
        for source in result["inputs"]["images"]:
            self.assertEqual(source["sha256"], by_id[source["id"]])

    def test_subpixel_window_records_half_size_and_full_support(self):
        detector = saved_observations()["detector"]
        self.assertEqual(detector["subpixel_half_window"], [11, 11])
        self.assertEqual(detector["subpixel_actual_window"], [23, 23])
        self.assertNotIn("subpixel_window", detector)

    def test_stored_errors_follow_the_projection_and_pose_conventions(self):
        observations = saved_observations()
        points = calibration.board_points(observations["board"])
        measured = {v["id"]: np.asarray(v["corners_px"]) for v in observations["views"]}
        result = calibration.read_calibration(DATA / "calibration.json")
        groups = [(result["fit_views"], range(54), "metrics", result["fit_metrics"]),
                  (result["selection"]["views"], observations["score_indices"], "score_metrics", result["selection"]["metrics"]),
                  (result["test"]["views"], observations["score_indices"], "score_metrics", result["test"]["metrics"])]
        for views, indices, key, aggregate in groups:
            residuals = []
            for view in views:
                pose = view["pose"]
                rotation = np.asarray(pose["world_to_camera"]["R"])
                translation = np.asarray(pose["world_to_camera"]["t"])
                inverse = np.asarray(pose["camera_to_world"]["R"])
                center = np.asarray(pose["camera_to_world"]["C"])
                np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(rotation), 1)
                np.testing.assert_allclose(inverse, rotation.T, atol=1e-12)
                np.testing.assert_allclose(center, -inverse @ translation, atol=1e-12)
                camera_points = points @ rotation.T + translation
                np.testing.assert_allclose(camera_points @ inverse.T + center, points, atol=1e-12)
                prediction = calibration.project_points(points, result["camera"], pose)
                np.testing.assert_allclose(prediction, view["predicted_px"], atol=1e-10)
                residual = (prediction - measured[view["id"]])[list(indices)]
                self.assertAlmostEqual(np.sqrt(np.mean(np.sum(residual**2, axis=1))), view[key]["rms_px"])
                residuals.extend(residual)
            self.assertAlmostEqual(calibration.error_metrics(residuals)["rms_px"], aggregate["rms_px"])
        self.assertEqual(result["test"]["metrics"]["point_count"], 84)
        # Reprojection accuracy is measured in pixels, not claimed metric truth.
        self.assertLess(result["test"]["metrics"]["rms_px"], 1)

    def test_rms_is_per_two_dimensional_point(self):
        metrics = calibration.error_metrics([[3, 4], [0, 0]])
        self.assertAlmostEqual(metrics["rms_px"], np.sqrt(12.5))
        self.assertEqual(metrics["max_distance_px"], 5)

    def test_a_shared_pose_and_score_corner_is_rejected(self):
        observations = saved_observations()
        observations["score_indices"][0] = observations["pose_indices"][0]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            calibration.validate_observations(observations)

    def test_portable_json_round_trip_and_invalid_intrinsics(self):
        original = calibration.read_calibration(DATA / "calibration.json")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera.json"
            calibration.write_json(path, original)
            self.assertEqual(calibration.read_calibration(path), original)
            original["camera"]["K"][0][0] = -1
            calibration.write_json(path, original)
            with self.assertRaisesRegex(ValueError, "camera matrix"):
                calibration.read_calibration(path)


@unittest.skipUnless(HAS_OPENCV, "Photographic reproduction needs requirements-calibration.txt")
class CalibrationReproductionTests(unittest.TestCase):
    def test_original_photographs_reproduce_the_stored_corners(self):
        detected = calibration.detect_observations()
        for actual, expected in zip(detected["views"], saved_observations()["views"]):
            self.assertEqual(actual["id"], expected["id"])
            self.assertTrue(actual["found"])
            np.testing.assert_allclose(actual["corners_px"], expected["corners_px"], atol=1e-3, rtol=0)

    def test_changed_final_test_measurements_cannot_choose_the_model(self):
        observations = saved_observations()
        changed = deepcopy(observations)
        for view in changed["views"]:
            if view["role"] == "test":
                view["corners_px"] = (np.asarray(view["corners_px"]) + [2, -3]).tolist()
        selected, candidates = calibration.select_model(observations)
        changed_selected, changed_candidates = calibration.select_model(changed)
        self.assertEqual(selected["camera"], changed_selected["camera"])
        self.assertEqual(candidates, changed_candidates)
        self.assertEqual(selected["camera"]["model"], "brown5")
        stored = calibration.read_calibration(DATA / "calibration.json")
        np.testing.assert_allclose(selected["camera"]["K"], stored["camera"]["K"], atol=1e-3, rtol=0)
        self.assertLess(candidates[1]["selection"]["metrics"]["rms_px"], candidates[0]["selection"]["metrics"]["rms_px"])

    def test_score_corners_are_not_used_to_estimate_a_new_pose(self):
        observations = saved_observations()
        camera = calibration.read_calibration(DATA / "calibration.json")["camera"]
        before_camera = deepcopy(camera)
        baseline = calibration.score_unseen_views(observations, camera, "test")
        changed = deepcopy(observations)
        for view in changed["views"]:
            if view["role"] == "test":
                pixels = np.asarray(view["corners_px"])
                pixels[changed["score_indices"]] += [2, -3]
                view["corners_px"] = pixels.tolist()
        perturbed = calibration.score_unseen_views(changed, camera, "test")
        for original, moved in zip(baseline["views"], perturbed["views"]):
            self.assertEqual(original["pose"], moved["pose"])
            self.assertEqual(original["predicted_px"], moved["predicted_px"])
        self.assertGreater(perturbed["metrics"]["rms_px"], baseline["metrics"]["rms_px"] + 2)
        self.assertEqual(camera, before_camera)

    def test_only_the_selected_model_reaches_final_test(self):
        original_score = calibration.score_unseen_views
        calls = []

        def record(observations, camera, role):
            calls.append((camera["model"], role))
            return original_score(observations, camera, role)

        with patch.object(calibration, "score_unseen_views", side_effect=record):
            result = calibration.calibrate_photographs(saved_observations())
        self.assertEqual(calls, [("pinhole", "selection"), ("brown5", "selection"), ("brown5", "test")])
        self.assertFalse(result["method"]["refit_after_selection"])


if __name__ == "__main__":
    unittest.main()
