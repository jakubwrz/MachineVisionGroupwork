"""CPU-only detector contracts with synthetic data and mocked YOLO; no model downloads.

Run: python -B -m unittest discover -s tests -p test_detection.py -v
All safeguards are required to pass; no expected failures or checkpoint inference.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from apple_counter import detection
from apple_counter.prepare_detection import instance_boxes, assign_groups

cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parents[2]


class TemporaryFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='detection_fixture_', dir=ROOT / 'eval_apples/tests')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def image(self, name='image.png', value=50):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((12, 16, 3), value, np.uint8)).save(p)
        return p

    def checkpoint(self, name='fake.pt', content=b'synthetic checkpoint bytes'):
        path = self.root / name
        path.write_bytes(content)
        return path


class MaskTests(TemporaryFixture):
    def test_palette_indices_are_not_palette_colors(self):
        ids = np.zeros((8, 12), np.uint8)
        ids[1:3, 2:5] = 3
        ids[7, 11] = 8
        image = Image.fromarray(ids).convert('P')
        image.putpalette([0] * 768)  # All palette colors identical; IDs still distinguish instances.
        path = self.root / 'palette.png'
        image.save(path)
        with Image.open(path) as reloaded:
            self.assertEqual(reloaded.mode, 'P')
            np.testing.assert_array_equal(np.asarray(reloaded), ids)
        # OpenCV color/grayscale decoding cannot recover these original palette IDs.
        self.assertFalse(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).any())
        np.testing.assert_array_equal(detection.mask_boxes(path), [[2, 1, 5, 3], [11, 7, 12, 8]])

    def test_gapped_ids_disconnected_parts_and_one_pixel(self):
        mask = np.zeros((8, 12), np.uint16)
        mask[0, 0] = 1
        mask[2:4, 3:6] = 300
        mask[7, 11] = 300
        path = self.root / 'ids16.png'
        Image.fromarray(mask).save(path)
        np.testing.assert_array_equal(detection.mask_boxes(path), [[0, 0, 1, 1], [3, 2, 12, 8]])
        boxes = instance_boxes(mask)
        self.assertEqual([b['instance_id'] for b in boxes], [1, 300])
        self.assertEqual([b['area_pixels'] for b in boxes], [1, 7])

    def test_empty_and_rgb_masks(self):
        p = self.root / 'empty.png'
        Image.fromarray(np.zeros((8, 12), np.uint8)).save(p)
        self.assertEqual(detection.mask_boxes(p).shape, (0, 4))
        with self.assertRaises(ValueError):
            detection.mask_boxes(self.image())

    def test_group_assignments_disjoint_and_order_independent(self):
        groups = {'a': 23, 'b': 34, 'c': 52, 'd': 66, 'e': 81, 'f': 100}
        a = assign_groups(groups, seed=42)
        self.assertEqual(a, assign_groups(dict(reversed(list(groups.items()))), seed=42))
        self.assertEqual(set(a), set(groups))
        self.assertEqual(set(a.values()), {'train', 'val', 'test'})
        with self.assertRaises(ValueError):
            assign_groups({'date1': 166, 'date2': 504})


class LoadingTests(TemporaryFixture):
    def test_official_coco_filename_fallback_sorting_empty_and_xywh(self):
        base = self.root / 'test_data/detection'
        base.mkdir(parents=True)
        # Deliberately unsorted IDs and mixed standard/nonstandard filename keys.
        gt = {'images': [{'id': 5, 'file_name': 'b.png'}, {'id': 2, 'filename': 'a.png'}],
              'annotations': [{'id': 1, 'image_id': 2, 'category_id': 0, 'bbox': [3., 4., 5., 6.]}],
              'categories': [{'id': 0, 'name': 'apple'}]}
        (base / 'ground_truth.json').write_text(json.dumps(gt))
        records = detection.load_records(self.root, self.root / 'unused', 'official_test')
        self.assertEqual([p.name for p, _ in records], ['a.png', 'b.png'])
        np.testing.assert_array_equal(records[0][1], [[3, 4, 8, 10]])
        self.assertEqual(records[1][1].shape, (0, 4))

    def test_internal_split_uses_source_masks_and_sorted_paths(self):
        prepared = self.root / 'prepared'
        mask_dir = self.root / 'detection/train/masks'
        mask_dir.mkdir(parents=True)
        for name in ('b.png', 'a.png'):
            p = prepared / 'images/val' / name
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.zeros((8, 12, 3), np.uint8)).save(p)
            m = np.zeros((8, 12), np.uint8)
            m[2:4, 3:6] = 7
            Image.fromarray(m).save(mask_dir / name)
        records = detection.load_records(self.root, prepared, 'val')
        self.assertEqual([p.name for p, _ in records], ['a.png', 'b.png'])
        np.testing.assert_array_equal(records[0][1], [[3, 2, 6, 4]])
        with self.assertRaises(FileNotFoundError):
            detection.load_records(self.root, prepared, 'test')

    def test_official_historical_extents_are_not_expanded(self):
        # A 3x2 mask extent creates [3,2,6,4] internally, but original official
        # exporter wrote width=max-min=2, height=1. Preserve supplied COCO [3,2,5,3].
        base = self.root / 'test_data/detection'
        base.mkdir(parents=True)
        (base / 'ground_truth.json').write_text(json.dumps({
            'images': [{'id': 0, 'filename': 'x.png'}],
            'annotations': [{'image_id': 0, 'bbox': [3, 2, 2, 1]}]}))
        records = detection.load_records(self.root, self.root, 'official_test')
        np.testing.assert_array_equal(records[0][1], [[3, 2, 5, 3]])


class LocalizationTests(unittest.TestCase):
    def test_iou_geometry_and_empty_shapes(self):
        a = [[0, 0, 2, 2], [2, 0, 4, 2], [0, 0, 0, 2]]
        b = [[0, 0, 2, 2], [1, 0, 3, 2]]
        np.testing.assert_allclose(detection.iou_matrix(a, b), [[1, 1/3], [0, 1/3], [0, 0]])
        self.assertEqual(detection.iou_matrix([], b).shape, (0, 2))
        self.assertEqual(detection.iou_matrix(a, []).shape, (3, 0))

    def test_duplicate_predictions_are_false_positives_and_threshold_is_inclusive(self):
        records = [(Path('a.png'), np.array([[0, 0, 2, 2], [5, 5, 7, 7]])),
                   (Path('b.png'), np.empty((0, 4)))]
        predictions = [{'image': 'a.png', 'boxes': [[0, 0, 2, 2], [0, 0, 2, 2], [5, 5, 7, 7]],
                        'scores': [.9, .8, .5]},
                       {'image': 'b.png', 'boxes': [[0, 0, 1, 1]], 'scores': [.49]}]
        m = detection.localization_metrics(records, predictions, .5)
        self.assertEqual((m['tp'], m['fp'], m['fn']), (2, 1, 0))
        self.assertAlmostEqual(m['precision'], 2/3)
        self.assertEqual(m['recall'], 1)
        self.assertAlmostEqual(m['f1'], .8)

    def test_exact_iou_half_matches_and_no_predictions(self):
        records = [(Path('a.png'), np.array([[0, 0, 2, 2]]))]
        p = [{'image': 'a.png', 'boxes': [[0, 0, 1, 2]], 'scores': [.5]}]
        self.assertEqual(detection.localization_metrics(records, p, .5)['tp'], 1)
        m = detection.localization_metrics(records, p, .6)
        self.assertEqual((m['tp'], m['fp'], m['fn']), (0, 0, 1))

    def test_second_best_unused_ground_truth_can_match(self):
        gt = [[0, 0, 4, 4], [1, 0, 5, 4]]
        records = [(Path('a.png'), np.array(gt))]
        p = [{'image': 'a.png', 'boxes': [gt[0], gt[0]], 'scores': [.9, .8]}]
        self.assertEqual(detection.localization_metrics(records, p, .5)['tp'], 2)

    def test_rejects_truncated_prediction_list(self):
        # Missing predictions must not silently drop images and false negatives.
        records = [(Path('a.png'), np.array([[0, 0, 2, 2]]))]
        with self.assertRaises(ValueError):
            detection.localization_metrics(records, [], .5)

    def test_rejects_wrong_prediction_image_identity(self):
        records = [(Path('a.png'), np.array([[0, 0, 2, 2]]))]
        predictions = [{'image': 'other.png', 'boxes': [[0, 0, 2, 2]], 'scores': [.9]}]
        with self.assertRaises(ValueError):
            detection.localization_metrics(records, predictions, .5)


class FakeArray:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)
    def cpu(self):
        return self
    def numpy(self):
        return self.values
    def __ge__(self, value):
        return self.values >= value


class FakeBoxes:
    def __init__(self, boxes, scores):
        self.xyxy = FakeArray(np.asarray(boxes).reshape(-1, 4))
        self.conf = FakeArray(scores)
    def __len__(self):
        return len(self.conf.values)


class FakeResult:
    def __init__(self, boxes, scores):
        self.boxes = FakeBoxes(boxes, scores)
    def __getitem__(self, keep):
        return FakeResult(self.boxes.xyxy.values[keep], self.boxes.conf.values[keep])
    def plot(self, **kwargs):
        return np.zeros((64, 64, 3), np.uint8)


class PredictionTests(TemporaryFixture):
    def test_run_predictions_forwards_fixed_nms_cpu_and_handles_empty(self):
        boxes = FakeBoxes([[1, 2, 3, 4]], [.7])
        model = Mock(names={0: 'apple'})
        model.predict.side_effect = [[SimpleNamespace(boxes=boxes)], [SimpleNamespace(boxes=FakeBoxes([], []))]]
        records = [(Path('a.png'), []), (Path('b.png'), [])]
        p, seconds = detection.run_predictions(model, records, size=1280, confidence=.01, iou=.6, device='cpu')
        self.assertEqual(p, [{'image': 'a.png', 'boxes': [[1., 2., 3., 4.]], 'scores': [.7]},
                             {'image': 'b.png', 'boxes': [], 'scores': []}])
        self.assertGreaterEqual(seconds, 0)
        self.assertEqual(model.predict.call_args_list[0].kwargs,
                         {'imgsz': 1280, 'conf': .01, 'iou': .6, 'max_det': 500, 'device': 'cpu', 'verbose': False})

    def test_selection_uses_validation_only_and_minimizes_count_error(self):
        records = [(Path('a.png'), np.array([[0, 0, 2, 2]])), (Path('b.png'), np.empty((0, 4)))]
        predictions = [{'image': 'a.png', 'boxes': [[0, 0, 2, 2], [3, 3, 5, 5]], 'scores': [.9, .2]},
                       {'image': 'b.png', 'boxes': [[0, 0, 1, 1]], 'scores': [.1]}]
        weights = self.checkpoint()
        args = SimpleNamespace(data=self.root, prepared=self.root, weights=str(weights),
                               out=self.root / 'selection', size=960, device='cpu')
        fake_ultralytics = SimpleNamespace(YOLO=Mock(return_value=Mock(names={0: 'apple'})))
        with patch.dict(sys.modules, {'ultralytics': fake_ultralytics}), \
             patch.object(detection, 'load_records', return_value=records) as load, \
             patch.object(detection, 'run_predictions', return_value=(predictions, 1.0)), \
             patch.object(detection, 'write_results'), patch('builtins.print'):
            detection.select(args)
        load.assert_called_once_with(args.data, args.prepared, 'val')
        selection = json.loads((args.out / 'selection.json').read_text())
        self.assertEqual(selection['confidence'], .225)  # first threshold strictly above .2
        self.assertEqual(selection['validation']['mae'], 0)
        self.assertEqual(selection['validation']['predicted_total'], 1)
        self.assertEqual(selection['iou'], .6)
        self.assertEqual(selection['weights_sha256'], hashlib.sha256(weights.read_bytes()).hexdigest())
        self.assertEqual(selection['weights'], str(weights.resolve()))

    def test_write_results_count_metrics_groups_and_examples(self):
        a = self.image('20150921_131346_image1.png')
        b = self.image('dataset1_front_1.png')
        records = [(a, np.array([[0, 0, 2, 2]])), (b, np.empty((0, 4)))]
        p = [{'image': a.name, 'boxes': [[0, 0, 2, 2], [3, 3, 4, 4]], 'scores': [.8, .1]},
             {'image': b.name, 'boxes': [[0, 0, 2, 2]], 'scores': [.8]}]
        out = self.root / 'reports'
        out.mkdir()
        m = detection.write_results(out, 'test', records, p, {'confidence': .5, 'imgsz': 960}, 2)
        self.assertEqual(m['mae'], .5)
        self.assertEqual(m['bias'], .5)
        self.assertEqual(m['images_per_second'], 1)
        self.assertEqual(set(m['per_sequence']), {'20150921_131346', 'dataset1_front'})
        with (out / 'test_predictions.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['predicted_count'] for r in rows], ['1', '1'])
        self.assertEqual(len(list((out / 'test_examples').glob('*.jpg'))), 2)

    def test_orchard_predict_counts_post_nms_boxes_and_uses_selection(self):
        from apple_counter import predict as predict_module
        source = self.image('input.png')
        selection = self.root / 'selection.json'
        weights = self.checkpoint()
        selection.write_text(json.dumps({'confidence': .225, 'imgsz': 1280, 'iou': .6,
                                         'weights_sha256': detection.checkpoint_sha256(weights)}))
        result = FakeResult([[1, 2, 3, 4], [5, 6, 7, 8], [0, 0, 1, 1]], [.9, .225, .224])
        model = Mock(names={0: 'apple'})
        model.predict.return_value = [result]
        args = SimpleNamespace(source=str(source), out=str(self.root / 'prediction'), mode='orchard',
                               weights=str(weights), selection=str(selection), device='cpu')
        with patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=Mock(return_value=model))}), \
             patch.object(predict_module, 'seed_everything'), patch('builtins.print'):
            predict_module.predict(args)
        self.assertEqual(model.predict.call_args.kwargs,
                         {'imgsz': 1280, 'conf': .01, 'iou': .6, 'max_det': 500, 'device': 'cpu', 'verbose': False})
        p = json.loads((Path(args.out) / 'predictions.json').read_text())
        self.assertEqual(p[0]['count'], 2)
        self.assertEqual(len(list(Path(args.out).glob('*.jpg'))), 1)


class SafeguardTests(TemporaryFixture):
    def test_checkpoint_hash_accepts_identical_bytes_rejects_changed_bytes(self):
        weights = self.checkpoint()
        expected = hashlib.sha256(weights.read_bytes()).hexdigest()
        self.assertEqual(detection.checkpoint_sha256(weights), expected)
        copied = self.checkpoint('renamed.pt', weights.read_bytes())
        detection.verify_selection_checkpoint({'weights_sha256': expected.upper()}, copied)
        copied.write_bytes(b'different checkpoint')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            detection.verify_selection_checkpoint({'weights_sha256': expected}, copied)

    def test_legacy_hash_warning_and_malformed_hash_rejected(self):
        with self.assertWarnsRegex(RuntimeWarning, 'Legacy selection'):
            detection.verify_selection_checkpoint({'confidence': .5}, self.root / 'not_loaded.pt')
        for digest in ('', 'xyz', 'z' * 64, 123):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                detection.verify_selection_checkpoint({'weights_sha256': digest}, self.root / 'not_loaded.pt')

    def test_single_apple_class_required(self):
        for names in ({0: 'apple'}, ['apple'], (' APPLE ',)):
            detection.validate_apple_model(SimpleNamespace(names=names))
        for names in ({0: 'apple', 1: 'person'}, ['pear'], [], {}, None, 'apple'):
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, 'single-class apple'):
                detection.validate_apple_model(SimpleNamespace(names=names))
        model = Mock(names={0: 'person', 1: 'apple'})
        with self.assertRaises(ValueError):
            detection.run_predictions(model, [], device='cpu')
        model.predict.assert_not_called()

    def test_prediction_arrays_and_report_alignment_are_validated(self):
        records = [(Path('a.png'), np.empty((0, 4)))]
        bad = [
            {'image': 'a.png', 'boxes': [[0, 0, 1, 1]], 'scores': []},
            {'image': 'a.png', 'boxes': [[0, 0, 1]], 'scores': [.9]},
            {'image': 'a.png', 'boxes': [[0, 0, 1, 1]], 'scores': [[.9]]},
            {'image': 'a.png', 'boxes': [[0, 0, 1, 1]], 'scores': [np.nan]},
            {'image': 'a.png', 'boxes': [[0, 0, np.inf, 1]], 'scores': [.9]},
            {'image': 'a.png', 'scores': []},
        ]
        for prediction in bad:
            with self.subTest(prediction=prediction), self.assertRaises(ValueError):
                detection.localization_metrics(records, [prediction], .5)
        with self.assertRaisesRegex(ValueError, 'length mismatch'):
            detection.write_results(self.root, 'test', records, [], {'confidence': .5, 'imgsz': 960}, 1)
        self.assertFalse((self.root / 'test_metrics.json').exists())

    def test_evaluate_rejects_wrong_checkpoint_before_model_or_records(self):
        weights = self.checkpoint()
        selection = self.root / 'selection.json'
        selection.write_text(json.dumps({'weights_sha256': '0' * 64, 'confidence': .5, 'imgsz': 960, 'iou': .6}))
        args = SimpleNamespace(out=self.root / 'eval', selection=selection, weights=weights,
                               data=self.root, prepared=self.root, split='official_test', device='cpu')
        yolo = Mock()
        with patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=yolo)}), \
             patch.object(detection, 'load_records') as load:
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                detection.evaluate(args)
        yolo.assert_not_called()
        load.assert_not_called()

    def test_evaluate_accepts_bound_checkpoint_and_warns_for_legacy(self):
        weights = self.checkpoint()
        selection = self.root / 'selection.json'
        args = SimpleNamespace(out=self.root / 'eval', selection=selection, weights=weights,
                               data=self.root, prepared=self.root, split='test', device='cpu')
        records = [(Path('a.png'), np.empty((0, 4)))]
        predictions = [{'image': 'a.png', 'boxes': [], 'scores': []}]
        model = Mock(names={0: 'apple'})
        for legacy in (False, True):
            config = {'confidence': .5, 'imgsz': 960, 'iou': .6}
            if not legacy:
                config['weights_sha256'] = detection.checkpoint_sha256(weights)
            selection.write_text(json.dumps(config))
            with patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=Mock(return_value=model))}), \
                 patch.object(detection, 'load_records', return_value=records), \
                 patch.object(detection, 'run_predictions', return_value=(predictions, .1)) as run, \
                 patch.object(detection, 'write_results', return_value={}), patch('builtins.print'):
                if legacy:
                    with self.assertWarnsRegex(RuntimeWarning, 'Legacy selection'):
                        detection.evaluate(args)
                else:
                    detection.evaluate(args)
            run.assert_called_once_with(model, records, 960, .01, .6, 'cpu')

    def orchard_fixture(self, names=None, scores=None):
        from apple_counter import predict as predict_module
        source = self.image('input.png')
        weights = self.checkpoint()
        selection = self.root / 'selection.json'
        selection.write_text(json.dumps({'confidence': .5, 'imgsz': 960, 'iou': .6,
                                         'weights_sha256': detection.checkpoint_sha256(weights)}))
        model = Mock(names={0: 'apple'} if names is None else names)
        scores = [.5] if scores is None else scores
        model.predict.return_value = [FakeResult([[1, 2, 3, 4]] * len(scores), scores)]
        args = SimpleNamespace(source=source, out=self.root / 'out', mode='orchard', weights=weights,
                               selection=selection, device='cpu')
        return predict_module, model, args

    def test_orchard_rejects_wrong_checkpoint_before_model_load(self):
        module, model, args = self.orchard_fixture()
        args.weights.write_bytes(b'changed after threshold selection')
        yolo = Mock(return_value=model)
        with patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=yolo)}), \
             patch.object(module, 'seed_everything'):
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                module.predict(args)
        yolo.assert_not_called()
        model.predict.assert_not_called()

    def test_orchard_rejects_multiclass_and_warns_for_legacy(self):
        module, model, args = self.orchard_fixture(names={0: 'apple', 1: 'person'})
        with patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=Mock(return_value=model))}), \
             patch.object(module, 'seed_everything'):
            with self.assertRaisesRegex(ValueError, 'single-class apple'):
                module.predict(args)
        model.predict.assert_not_called()
        model.names = {0: 'apple'}
        config = json.loads(args.selection.read_text())
        del config['weights_sha256']
        args.selection.write_text(json.dumps(config))
        with patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=Mock(return_value=model))}), \
             patch.object(module, 'seed_everything'), patch('builtins.print'), \
             self.assertWarnsRegex(RuntimeWarning, 'Legacy selection'):
            module.predict(args)
        self.assertEqual(json.loads((args.out / 'predictions.json').read_text())[0]['count'], 1)

    def test_orchard_filters_all_low_confidence_boxes_from_count_and_output(self):
        module, model, args = self.orchard_fixture(scores=[.1, .49])
        with patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=Mock(return_value=model))}), \
             patch.object(module, 'seed_everything'), patch('builtins.print'):
            module.predict(args)
        prediction = json.loads((args.out / 'predictions.json').read_text())[0]
        self.assertEqual(prediction['count'], 0)
        self.assertEqual(prediction['boxes'], [])
        self.assertEqual(prediction['confidence'], [])

    def test_orchard_float32_boundary_matches_evaluation_promotion(self):
        module, model, args = self.orchard_fixture(scores=[.225, .23])
        config = json.loads(args.selection.read_text())
        config['confidence'] = .225
        args.selection.write_text(json.dumps(config))
        result = model.predict.return_value[0]
        result.boxes.conf.values = np.array([.225, .23], dtype=np.float32)
        # Stored float32(.225) is just below the Python threshold .225. Evaluation
        # converts stored scores to Python float before comparison, so only .23 passes.
        self.assertLess(float(result.boxes.conf.values[0]), .225)
        expected = sum(float(score) >= .225 for score in result.boxes.conf.values)
        with patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=Mock(return_value=model))}), \
             patch.object(module, 'seed_everything'), patch('builtins.print'):
            module.predict(args)
        prediction = json.loads((args.out / 'predictions.json').read_text())[0]
        self.assertEqual(prediction['count'], expected)
        self.assertEqual(prediction['count'], 1)

    def test_directory_inference_excludes_output_subtree_on_repeated_runs(self):
        module, model, args = self.orchard_fixture()
        source = self.root / 'inputs'
        self.image('inputs/a.png')
        self.image('inputs/sub/b.jpg')
        self.image('inputs/predictions/old_count1.jpg')
        self.image('inputs/predictions/deep/old.png')
        (source / 'directory.png').mkdir()  # suffix alone must not select a directory.
        args.source, args.out = source, source / 'predictions'
        with patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=Mock(return_value=model))}), \
             patch.object(module, 'seed_everything'), patch('builtins.print'):
            module.predict(args)
            self.assertEqual(model.predict.call_count, 2)
            model.predict.reset_mock()
            module.predict(args)
        self.assertEqual(model.predict.call_count, 2)
        paths = [Path(call.args[0]) for call in model.predict.call_args_list]
        self.assertEqual({p.name for p in paths}, {'a.png', 'b.jpg'})
        self.assertTrue(all(not p.is_relative_to(args.out) for p in paths))
        args.out = args.source
        with patch.object(module, 'seed_everything'), self.assertRaisesRegex(ValueError, 'must differ'):
            module.predict(args)

    def test_patch_prediction_matches_cpu_autocast_tta_and_float32_probability_contract(self):
        import torch
        from apple_counter import predict as module
        source = self.image('patch.png')
        model = Mock(return_value=torch.tensor([[0, 0, 8, 0, 0, 0, 0]], dtype=torch.float64))
        checkpoint = {'size': 8, 'decode': 'mode', 'tta': True}
        args = SimpleNamespace(source=source, out=self.root / 'patch_out', mode='patch',
                               weights='mocked.pt', selection=None, device='cpu')
        with patch.object(module, 'seed_everything'), \
             patch.object(module, 'load_model', return_value=(model, checkpoint)) as load, \
             patch.object(module, 'decode', wraps=module.decode) as decode, \
             patch.object(torch, 'autocast', wraps=torch.autocast) as autocast, patch('builtins.print'):
            module.predict(args)
        self.assertEqual(load.call_args.args[1], torch.device('cpu'))
        autocast.assert_called_once_with(device_type='cpu', enabled=False)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(model.call_args_list[0].args[0].dtype, torch.float32)
        torch.testing.assert_close(model.call_args_list[1].args[0], model.call_args_list[0].args[0].flip(-1))
        self.assertEqual(decode.call_args.args[0].dtype, np.float32)
        prediction = json.loads((args.out / 'predictions.json').read_text())[0]
        self.assertEqual(prediction['count'], 2)
        expected = torch.tensor([[0, 0, 8, 0, 0, 0, 0]], dtype=torch.float64).softmax(1).float().numpy()[0]
        np.testing.assert_array_equal(prediction['probabilities'], expected.astype(np.float64))


if __name__ == '__main__':
    unittest.main()
