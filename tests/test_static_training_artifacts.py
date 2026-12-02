"""Keep the downloadable L07 runs, continuation state and browser data together."""
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import unittest


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/static-training-example'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class StaticTrainingArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = read(DATA / 'study.json')
        cls.config = read(DATA / 'config.json')
        cls.views = read(DATA / 'views.json')

    def test_complete_runs_match_configuration_and_current_sources(self):
        study = self.study
        self.assertEqual(study['format'], 'gs-course-static-study-v1')
        self.assertEqual(study['options'], self.config)
        self.assertEqual(study['source_hash_normalization'], 'CRLF-to-LF')
        self.assertEqual(study['data_fingerprint'], digest(study['dataset']))
        self.assertEqual(study['dataset']['source_scene_sha256'], file_hash(ROOT / self.config['data']['scene_path']))
        self.assertEqual(study['dataset']['pose_report_sha256'], file_hash(ROOT / self.config['data']['report_path']))
        expected_sources = {'static_training.py', 'static_losses.py', 'static_training_data.py',
                            'render_scene.py', 'render_geometry.py', 'render_appearance.py',
                            'camera_math.py', 'scripts/train_static.py'}
        self.assertEqual(set(study['code']), expected_sources)
        for name, expected in study['code'].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest(), expected, name)
        self.assertEqual(len(study['cases']), 9)
        self.assertEqual([r['id'] for r in study['cases']], [c['id'] for c in self.config['cases']])
        for run, case in zip(study['cases'], self.config['cases']):
            with self.subTest(case=run['id']):
                self.assertEqual((run['status'], run['steps'], run['initial_splats']), ('complete', 600, 192))
                checkpoint = read(DATA / run['checkpoint_path'])
                identity = dict(data_fingerprint=study['data_fingerprint'], options=self.config,
                                case=case, code=study['code'], source_hash_normalization='CRLF-to-LF')
                self.assertEqual(checkpoint['format'], 'gs-course-static-run-v1')
                self.assertEqual(checkpoint['identity'], identity)
                self.assertEqual(checkpoint['fingerprint'], digest(identity))
                self.assertEqual(run['fingerprint'], checkpoint['fingerprint'])
                self.assertEqual(checkpoint['trainer']['step'], 600)
                self.assertEqual(checkpoint['trainer']['config'], run['configuration'])
                self.assertEqual(checkpoint['trainer']['events'], run['events'])
                self.assertEqual(checkpoint['trainer']['scene'], read(DATA / run['scene_path']))

    def test_snapshots_are_complete_unchanged_and_share_the_initial_scene(self):
        initial = None
        for run in self.study['cases']:
            with self.subTest(case=run['id']):
                self.assertEqual([s['step'] for s in run['snapshots']], list(range(0, 601, 100)))
                checkpoint = read(DATA / run['checkpoint_path'])
                self.assertEqual(len(checkpoint['snapshots']), 7)
                for snapshot, local in zip(run['snapshots'], checkpoint['snapshots']):
                    self.assertEqual(snapshot, {**local, 'path': run['id'] + '/' + local['path']})
                    path = (DATA / snapshot['path']).resolve()
                    self.assertTrue(path.is_relative_to(DATA.resolve()))
                    self.assertEqual(file_hash(path), snapshot['sha256'], snapshot['path'])
                scene = read(DATA / run['snapshots'][0]['path'])
                # SH0 and SH2 store different coefficient counts but start from
                # the same physical colors, geometry and zero higher orders.
                for splat in scene['splats']:
                    coefficients = splat.pop('sh_coefficients')
                    self.assertTrue(all(c == 0 for row in coefficients[1:] for c in row))
                    splat['sh_constant'] = coefficients[0]
                if initial is None:
                    initial = scene
                self.assertEqual(scene, initial)

    def test_photographic_split_and_history_do_not_leak_test_rgb(self):
        images = self.study['dataset']['images']
        expected = {image['name']: image['split'] for image in images}
        self.assertEqual(Counter(expected.values()), {'train': 17, 'validation': 3, 'test': 1})
        self.assertEqual(expected['DSC_4040.jpg'], 'test')
        self.assertEqual({name for name, split in expected.items() if split == 'validation'},
                         set(self.config['data']['validation_names']))
        self.assertEqual({v['name']: v['split'] for v in self.views}, expected)
        self.assertEqual(len(self.views), 21)
        for image, view in zip(images, self.views):
            self.assertEqual(view['name'], image['name'])
            self.assertEqual(file_hash(ROOT / self.config['data']['images_dir'] / image['name']), image['sha256'])
            self.assertEqual(view['image_size_px'], [80, 53])
            self.assertEqual(len(view['target_linear']), 53)
            self.assertTrue(all(len(row) == 80 and all(len(rgb) == 3 and all(math.isfinite(c) and 0 <= c <= 1 for c in rgb) for rgb in row) for row in view['target_linear']))
        for run in self.study['cases']:
            self.assertEqual({v['name']: v['split'] for v in run['views']}, expected)
            self.assertEqual({k: v['views'] for k, v in run['metrics'].items()}, {'train': 17, 'validation': 3, 'test': 1})
            checkpoint = read(DATA / run['checkpoint_path'])
            self.assertEqual(checkpoint['history'], run['history'])
            for point in run['history']:
                self.assertEqual(set(point['metrics']), {'train', 'validation'})
                self.assertTrue(all(expected[name] == 'train' for name in point.get('frame_ids', [])))

    def test_interventions_share_one_checkpoint_and_equal_repair_budget(self):
        folder = DATA / 'interventions'
        report = read(folder / 'interventions.json')
        mixed = next(r for r in self.study['cases'] if r['id'] == 'mixed')
        self.assertEqual(report['format'], 'gs-course-static-interventions-v1')
        self.assertEqual(report['source_checkpoint_sha256'], file_hash(DATA / mixed['checkpoint_path']))
        self.assertEqual(report['data_fingerprint'], self.study['data_fingerprint'])
        self.assertEqual(report['source_step'], 600)
        self.assertEqual([c['kind'] for c in report['cases']], ['none', 'clone', 'split', 'prune', 'reset'])
        changes = {'none': 0, 'clone': 1, 'split': 1, 'prune': -1, 'reset': 0}
        for case in report['cases']:
            with self.subTest(intervention=case['kind']):
                self.assertEqual((case['repair_steps'], case['final_step']), (50, 650))
                self.assertEqual(case['before'], mixed['metrics'])
                for field in ('immediate_scene', 'repaired_scene'):
                    scene = read(folder / case[field])
                    self.assertEqual(scene['format'], 'gs-course-render-v1')
                    self.assertEqual(len(scene['splats']), mixed['final_splats'] + changes[case['kind']])

    def test_device_benchmarks_share_inputs_settings_and_current_sources(self):
        sources = {name: hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                   for name in ('static_training.py', 'static_losses.py', 'scripts/benchmark_static_render.py')}
        common = None

        def finite_numbers(value):
            if isinstance(value, dict):
                for item in value.values():
                    finite_numbers(item)
            elif isinstance(value, list):
                for item in value:
                    finite_numbers(item)
            elif isinstance(value, (int, float)):
                self.assertTrue(math.isfinite(value))

        for device in ('cpu', 'xpu'):
            for backend in ('dense', 'tiled'):
                with self.subTest(device=device, backend=backend):
                    report = read(DATA / f'benchmark-{device}-{backend}.json')
                    self.assertEqual((report['format'], report['status']), ('gs-course-render-benchmark-v1', 'completed'))
                    self.assertEqual(report['device']['type'], device)
                    self.assertIs(report['device']['available'], True)
                    self.assertTrue(report['device']['name'])
                    self.assertEqual(report['work']['backend'], backend)
                    self.assertEqual(report['render_options']['backend'], backend)
                    self.assertFalse(any('fallback' in warning.lower() or 'fall back' in warning.lower()
                                         for warning in report['runtime_warnings']))
                    self.assertEqual(report['source_hash_normalization'], 'CRLF-to-LF')
                    self.assertEqual(report['scene_sha256'], digest(report['scene']))
                    target = copy.deepcopy(report['scene'])
                    target['splats'][0]['center'][0] += .1
                    self.assertEqual(report['target_scene_sha256'], digest(target))
                    self.assertEqual(report['target_rule'], 'first world center x += 0.1; dense CPU float64 reference')
                    settings = {key: report[key] for key in ('scene_sha256', 'target_scene_sha256', 'dtype',
                                'sh_degree', 'threads', 'repeats', 'warmup', 'torch_version')}
                    settings['render_options'] = {key: value for key, value in report['render_options'].items() if key != 'backend'}
                    if common is None:
                        common = settings
                    self.assertEqual(settings, common)
                    self.assertGreaterEqual(report['repeats'], 1)
                    self.assertGreaterEqual(report['warmup'], 1)
                    self.assertTrue(math.isfinite(report['loss']))
                    for comparison in ('against_cpu_float64_dense', 'against_same_dtype_cpu_backend', 'cpu_same_backend_against_dense'):
                        metrics = report[comparison]
                        finite_numbers(metrics)
                        self.assertGreaterEqual(metrics['max_rgb_error'], 0)
                        self.assertGreaterEqual(metrics['rgb_rmse'], 0)
                        self.assertEqual(set(metrics['gradients']), {'centers', 'log_scales', 'quaternions',
                                         'opacity_logits', 'color_logits', 'sh_coefficients'})
                        self.assertTrue(any(gradient['active'] for gradient in metrics['gradients'].values()))
                        for gradient in metrics['gradients'].values():
                            if not gradient['active']:
                                self.assertIs(gradient['same_active_branch'], True)
                    self.assertEqual(set(report['timing']), {'forward', 'loss_and_backward', 'total'})
                    for timing in report['timing'].values():
                        samples = timing['samples_seconds']
                        finite_numbers(timing)
                        self.assertEqual(len(samples), report['repeats'])
                        self.assertTrue(all(sample > 0 for sample in samples))
                        self.assertAlmostEqual(timing['mean_seconds'], statistics.mean(samples), places=12)
                        self.assertAlmostEqual(timing['median_seconds'], statistics.median(samples), places=12)
                        self.assertEqual((timing['min_seconds'], timing['max_seconds']), (min(samples), max(samples)))
                    self.assertEqual(report['source_sha256'], sources)


if __name__ == '__main__':
    unittest.main()
