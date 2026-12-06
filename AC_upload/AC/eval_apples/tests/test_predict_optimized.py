"""CPU-only optimized deployment integration tests with synthetic files and mocks.

No real checkpoint is loaded and no dataset/test image or mask is opened. Hashing,
YOLO construction, and tiled inference are mocked; output serialization and image
annotation run on temporary synthetic RGB inputs.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import csv
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

prediction = importlib.import_module('apple_counter.predict')
cv2.setNumThreads(1)


class ArrayTensor:
    def __init__(self, array):
        self.array = np.asarray(array, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class FakeResult:
    """Small subset of Ultralytics Results, preserving post-filter plot evidence."""
    def __init__(self, boxes, scores, plotted):
        self.xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(scores, dtype=np.float32)
        self.boxes = FakeBoxes(xyxy=ArrayTensor(self.xyxy), conf=ArrayTensor(self.scores))
        self.plotted = plotted

    def __getitem__(self, keep):
        return FakeResult(self.xyxy[keep], self.scores[keep], self.plotted)

    def plot(self, labels=False):
        self.plotted.append({'boxes': self.xyxy.copy(), 'scores': self.scores.copy(), 'labels': labels})
        return np.full((96, 128, 3), 70, dtype=np.uint8)


class FakeBoxes(SimpleNamespace):
    def __len__(self):
        return len(self.conf.numpy())


class OptimizedPredictTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='predict_optimized_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'input.png'
        self.write_image(self.source)
        self.out = self.root / 'output'
        self.optimized_weights = str(self.root / 'optimized.pt')
        self.baseline_weights = str(self.root / 'baseline.pt')
        self.other_weights = str(self.root / 'different.pt')
        self.digests = {self.optimized_weights: 'a' * 64,
                        self.baseline_weights: 'b' * 64,
                        self.other_weights: 'c' * 64,
                        'models/20261113_215225_detector/weights/best.pt': 'b' * 64}
        self.model = Mock()
        self.model.names = {0: 'apple'}
        self.yolo = Mock(return_value=self.model)
        self.infer = Mock(return_value=(np.empty((0, 4)), np.empty(0)))
        self.hash_mock = Mock(side_effect=lambda weights: self.digests[str(weights)])
        patchers = [patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=self.yolo)}),
                    patch('apple_counter.tiled.infer_image', self.infer),
                    patch('apple_counter.detection.checkpoint_sha256', self.hash_mock),
                    patch.object(prediction, 'seed_everything')]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def write_image(path, value=70):
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), np.full((96, 128, 3), value, np.uint8))

    def selection(self, mode='tiled', confidence=.5, deployment=True, **updates):
        weights = self.optimized_weights if mode == 'tiled' else self.baseline_weights
        data = {'inference_mode': mode, 'confidence': confidence, 'imgsz': 960,
                'iou': .6, 'tile_size': 720, 'overlap': .22,
                'weights_sha256': self.digests[weights]}
        if deployment:
            data['deployment_weights'] = weights
        data.update(updates)
        path = self.root / ('selection_' + str(len(list(self.root.glob('selection_*.json')))) + '.json')
        path.write_text(json.dumps(data), encoding='utf-8')
        return path, data

    def args(self, selection, **updates):
        args = dict(source=str(self.source), out=str(self.out), mode='orchard',
                    weights=None, selection=str(selection), device='cpu')
        args.update(updates)
        return SimpleNamespace(**args)

    def read_outputs(self):
        details = json.loads((self.out / 'predictions.json').read_text())
        with (self.out / 'counts.csv').open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        return details, rows

    def test_tiled_count_json_csv_boxes_annotation_and_inclusive_threshold_agree(self):
        selection, data = self.selection()
        boxes = np.array([[10, 60, 18, 70], [25, 64, 34, 75], [50, 70, 60, 80]], dtype=float)
        scores = np.array([.9, .5, .499], dtype=np.float32)
        self.infer.return_value = boxes, scores
        with patch.object(prediction.cv2, 'rectangle', wraps=cv2.rectangle) as rectangle, \
             patch.object(prediction.cv2, 'putText', wraps=cv2.putText) as text:
            prediction.predict(self.args(selection))
        self.yolo.assert_called_once_with(self.optimized_weights)
        self.hash_mock.assert_called_once_with(self.optimized_weights)
        self.infer.assert_called_once_with(self.model, self.source.resolve(), data, 'cpu')
        self.model.predict.assert_not_called()
        details, rows = self.read_outputs()
        self.assertEqual(details[0]['count'], 2)
        self.assertEqual(rows[0]['predicted_count'], '2')
        self.assertEqual(details[0]['image'], rows[0]['image'])
        np.testing.assert_array_equal(details[0]['boxes'], boxes[:2])
        np.testing.assert_array_equal(details[0]['confidence'], scores[:2])
        self.assertEqual(rectangle.call_count, 3)  # Two selected boxes + header.
        self.assertEqual(rectangle.call_args_list[0].args[1:3], ((10, 60), (18, 70)))
        self.assertEqual(rectangle.call_args_list[1].args[1:3], ((25, 64), (34, 75)))
        self.assertEqual(text.call_args.args[1], 'Apples: 2 (tiled)')
        image = self.out / '00000_input_count2.jpg'
        self.assertTrue(image.is_file())
        self.assertEqual(cv2.imread(str(image)).shape, (96, 128, 3))

    def test_tiled_float32_boundary_matches_float64_evaluation(self):
        selection, _ = self.selection(confidence=.225)
        below = np.float32(.225)
        above = np.nextafter(below, np.float32(1))
        self.assertLess(float(below), .225)
        self.infer.return_value = np.array([[1, 60, 3, 63], [5, 60, 8, 64]], dtype=float), np.array([below, above])
        prediction.predict(self.args(selection))
        details, rows = self.read_outputs()
        self.assertEqual(details[0]['count'], 1)
        self.assertEqual(details[0]['boxes'], [[5., 60., 8., 64.]])
        self.assertEqual(rows[0]['predicted_count'], '1')

    def test_empty_tiled_candidates_produce_zero_consistent_outputs(self):
        selection, _ = self.selection()
        prediction.predict(self.args(selection))
        details, rows = self.read_outputs()
        self.assertEqual(details[0]['count'], 0)
        self.assertEqual(details[0]['boxes'], [])
        self.assertEqual(details[0]['confidence'], [])
        self.assertEqual(rows[0]['predicted_count'], '0')
        self.assertTrue((self.out / '00000_input_count0.jpg').exists())

    def test_all_tiled_candidates_below_threshold_produce_zero(self):
        selection, _ = self.selection()
        self.infer.return_value = np.array([[1, 60, 3, 63]], dtype=float), np.array([.49])
        prediction.predict(self.args(selection))
        details, rows = self.read_outputs()
        self.assertEqual(details[0]['count'], 0)
        self.assertEqual(details[0]['boxes'], [])
        self.assertEqual(rows[0]['predicted_count'], '0')

    def test_directory_excludes_nested_output_subtree_on_rerun(self):
        folder = self.root / 'folder'
        self.write_image(folder / 'b.png', 80)
        self.write_image(folder / 'nested/a.png', 90)
        self.out = folder / 'results'
        self.write_image(self.out / 'old_count99.jpg', 100)
        self.write_image(self.out / 'nested/old_count88.png', 110)
        selection, _ = self.selection()
        args = self.args(selection, source=str(folder), out=str(self.out))
        prediction.predict(args)
        prediction.predict(args)
        visited = [call.args[1] for call in self.infer.call_args_list]
        expected = sorted([folder / 'b.png', folder / 'nested/a.png'])
        self.assertEqual(visited, expected + expected)
        details, rows = self.read_outputs()
        self.assertEqual(len(details), 2)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(not Path(r['image']).is_relative_to(self.out) for r in details))

    def test_source_equals_output_rejected_before_yolo(self):
        selection, _ = self.selection()
        with self.assertRaisesRegex(ValueError, 'Output directory must differ'):
            prediction.predict(self.args(selection, source=str(self.root), out=str(self.root)))
        self.yolo.assert_not_called()
        self.infer.assert_not_called()

    def test_explicit_override_weights_must_match_selection_hash(self):
        selection, _ = self.selection()
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            prediction.predict(self.args(selection, weights=self.other_weights))
        self.hash_mock.assert_called_once_with(self.other_weights)
        self.yolo.assert_not_called()
        self.infer.assert_not_called()

    def test_selection_deployment_weights_hash_mismatch_rejected_before_yolo(self):
        selection, _ = self.selection(weights_sha256='c' * 64)
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            prediction.predict(self.args(selection))
        self.hash_mock.assert_called_once_with(self.optimized_weights)
        self.yolo.assert_not_called()

    def test_explicit_identical_checkpoint_overrides_deployment_weights(self):
        selection, _ = self.selection()
        self.digests[self.other_weights] = 'a' * 64
        prediction.predict(self.args(selection, weights=self.other_weights))
        self.hash_mock.assert_called_once_with(self.other_weights)
        self.yolo.assert_called_once_with(self.other_weights)

    def test_reject_nonapple_model_before_tiled_inference(self):
        selection, _ = self.selection()
        self.model.names = {0: 'apple', 1: 'leaf'}
        with self.assertRaisesRegex(ValueError, 'single-class apple'):
            prediction.predict(self.args(selection))
        self.infer.assert_not_called()
        self.model.predict.assert_not_called()

    def baseline_result(self):
        plotted = []
        result = FakeResult([[10, 60, 18, 70], [25, 64, 34, 75], [50, 70, 60, 80]], [.9, .5, .49], plotted)
        self.model.predict.return_value = [result]
        return plotted

    def test_explicit_baseline_selection_cli_uses_full_mode_and_own_weights(self):
        selection, _ = self.selection(mode='full')
        plotted = self.baseline_result()
        argv = ['predict', str(self.source), '--selection', str(selection), '--device', 'cpu', '--out', str(self.out)]
        with patch.object(sys, 'argv', argv):
            prediction.main()
        self.yolo.assert_called_once_with(self.baseline_weights)
        self.hash_mock.assert_called_once_with(self.baseline_weights)
        self.infer.assert_not_called()
        self.model.predict.assert_called_once_with(str(self.source.resolve()), imgsz=960, conf=.01,
                                                  iou=.6, max_det=500, device='cpu', verbose=False)
        details, rows = self.read_outputs()
        self.assertEqual(details[0]['count'], 2)
        self.assertEqual(rows[0]['predicted_count'], '2')
        self.assertEqual(len(plotted), 1)
        np.testing.assert_array_equal(details[0]['boxes'], plotted[0]['boxes'])
        self.assertEqual(len(plotted[0]['boxes']), 2)

    def test_legacy_selection_without_deployment_uses_baseline_path(self):
        selection, data = self.selection(mode='full', deployment=False)
        data.pop('inference_mode')
        selection.write_text(json.dumps(data), encoding='utf-8')
        self.baseline_result()
        prediction.predict(self.args(selection))
        self.yolo.assert_called_once_with('models/20261113_215225_detector/weights/best.pt')
        self.hash_mock.assert_called_once_with('models/20261113_215225_detector/weights/best.pt')
        self.infer.assert_not_called()

    def test_legacy_no_hash_warns_instead_of_silently_claiming_binding(self):
        selection, data = self.selection()
        del data['weights_sha256']
        selection.write_text(json.dumps(data), encoding='utf-8')
        with self.assertWarnsRegex(RuntimeWarning, 'Legacy selection'):
            prediction.predict(self.args(selection))
        self.hash_mock.assert_not_called()
        self.yolo.assert_called_once_with(self.optimized_weights)


class PredictCliDefaultTests(unittest.TestCase):
    def parse_without_running(self, exists, extra=()):
        argv = ['predict', 'synthetic_input.png', *extra]
        with patch.object(sys, 'argv', argv), \
             patch.object(prediction.Path, 'is_file', return_value=exists), \
             patch.object(prediction, 'predict') as run:
            prediction.main()
        run.assert_called_once()
        return run.call_args.args[0]

    def test_default_prefers_available_optimization_selection(self):
        args = self.parse_without_running(True)
        self.assertEqual(args.selection, 'results/20261115_082319_optimization/selection.json')
        self.assertIsNone(args.weights)
        self.assertEqual(args.mode, 'orchard')

    def test_default_falls_back_when_optimization_selection_absent(self):
        args = self.parse_without_running(False)
        self.assertEqual(args.selection, 'results/20261114_030046_detection/selection.json')

    def test_explicit_baseline_selection_overrides_available_optimization(self):
        args = self.parse_without_running(True, ['--selection', 'results/20261114_030046_detection/selection.json'])
        self.assertEqual(args.selection, 'results/20261114_030046_detection/selection.json')

    def test_explicit_weights_and_device_preserved(self):
        args = self.parse_without_running(True, ['--weights', 'same_copy.pt', '--device', 'cpu'])
        self.assertEqual(args.weights, 'same_copy.pt')
        self.assertEqual(args.device, 'cpu')


if __name__ == '__main__':
    unittest.main()
