"""CPU-only unit/contract tests; never train or evaluate a checkpoint.

Run with bundled Python: python -B -m unittest discover -s tests -p test_counting.py -v
Regression tests cover input-validation contracts and frozen exact-pixel split hygiene.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from apple_counter.common import count_metrics
from apple_counter.legacy_paths import translate
from apple_counter.counting import PatchCounter, PatchDataset, decode, probabilities
from apple_counter.baseline import hsv_count
from apple_counter.audit_counting import audit_counting, build_policy, decoded_pixel_sha256, main as audit_main

torch.set_num_threads(1)
cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parents[2]


class MetricsTests(unittest.TestCase):
    def test_known_metrics(self):
        m = count_metrics([0, 1, 2, 4], [0, 2, 0, 5])
        self.assertEqual(m['n_images'], 4)
        self.assertEqual(m['mae'], 1)
        self.assertAlmostEqual(m['rmse'], np.sqrt(1.5))
        self.assertEqual(m['bias'], 0)
        self.assertEqual(m['exact_accuracy'], .25)
        self.assertEqual(m['within_one'], .75)
        self.assertEqual(m['true_total'], 7)
        self.assertEqual(m['predicted_total'], 7)
        self.assertEqual(m['aggregate_relative_error'], 0)

    def test_zero_total_and_fractional_predictions(self):
        m = count_metrics([0, 0], [.5, 1.5])
        self.assertEqual(m['aggregate_relative_error'], 2)
        self.assertEqual(m['bias'], 1)
        self.assertEqual(m['exact_accuracy'], 0)
        self.assertEqual(m['within_one'], .5)

    def test_invalid_vectors_are_rejected(self):
        for actual, predicted in [([], []), ([1], [1, 2]), ([1], [[1]]),
                                  ([1], [np.nan]), ([1], [np.inf])]:
            with self.subTest(actual=actual, predicted=predicted):
                with self.assertRaises(ValueError):
                    count_metrics(actual, predicted)

    def test_rejects_matrix_instead_of_count_vector(self):
        # Regression: equal-shaped matrices must not masquerade as count vectors.
        with self.assertRaises(ValueError):
            count_metrics([[0, 1], [2, 3]], [[0, 1], [2, 3]])

    def test_rejects_empty_matrix(self):
        # Regression: len(shape=(1,0)) is one, but the vector is invalid.
        with self.assertRaises(ValueError):
            with np.errstate(invalid='ignore', divide='ignore'):
                count_metrics(np.empty((1, 0)), np.empty((1, 0)))

    def test_scalar_has_documented_validation_error(self):
        with self.assertRaises(ValueError):
            count_metrics(1, 1)

    def test_infinite_actual_has_validation_error(self):
        # Regression: reject nonfinite truth before totals can overflow.
        with self.assertRaises(ValueError):
            count_metrics([np.inf], [1])


class DecodeTests(unittest.TestCase):
    def test_one_hot_all_classes_and_batch_shape(self):
        for method in ('mode', 'median', 'rounded_mean'):
            with self.subTest(method=method):
                result = decode(np.eye(7), method)
                np.testing.assert_array_equal(result, np.arange(7))
                self.assertEqual(result.shape, (7,))
                self.assertTrue(np.issubdtype(result.dtype, np.integer))
                self.assertEqual(decode(np.eye(7)[:0], method).shape, (0,))

    def test_distinct_decision_rules(self):
        p = np.array([[.4, 0, .35, 0, 0, 0, .25]])
        self.assertEqual(decode(p, 'mode').item(), 0)
        self.assertEqual(decode(p, 'median').item(), 2)
        self.assertEqual(decode(p, 'rounded_mean').item(), 2)

    def test_tie_conventions(self):
        p = np.array([[.5, .5, 0, 0, 0, 0, 0], [0, .5, .5, 0, 0, 0, 0]])
        np.testing.assert_array_equal(decode(p, 'mode'), [0, 1])
        np.testing.assert_array_equal(decode(p, 'median'), [0, 1])
        # np.rint deliberately uses ties-to-even, not half-up rounding.
        np.testing.assert_array_equal(decode(p, 'rounded_mean'), [0, 2])

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            decode(np.eye(7), 'invalid')

    def test_rejects_wrong_class_dimension(self):
        for method in ('mode', 'median', 'rounded_mean'):
            with self.subTest(method=method):
                with self.assertRaises(ValueError):
                    decode(np.ones((2, 8)) / 8, method)

    def test_invalid_probability_values_and_dimensions(self):
        invalid = [np.ones(7) / 7, np.zeros((2, 7)),
                   np.full((2, 7), np.nan), np.full((2, 7), np.inf),
                   np.array([[1.1, -.1, 0, 0, 0, 0, 0]])]
        for method in ('mode', 'median', 'rounded_mean'):
            for p in invalid:
                with self.subTest(method=method, shape=p.shape):
                    with self.assertRaises(ValueError):
                        decode(p, method)

    def test_mixed_precision_probability_sum_tolerance(self):
        p = np.array([[0, 0, 0, 1.0004, 0, 0, 0]], dtype=np.float32)
        for method in ('mode', 'median', 'rounded_mean'):
            np.testing.assert_array_equal(decode(p, method), [3])


class FixtureDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='counting_fixture_', dir=ROOT / 'eval_apples/tests')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for split in ('train', 'val'):
            base = self.root / 'counting' / split
            (base / 'images').mkdir(parents=True)
            (base / f'{split}_ground_truth.txt').write_text('Image,count\nb.png,2\na.png,0\n')
            for name in ('a.png', 'b.png'):
                cv2.imwrite(str(base / 'images' / name), np.full((9, 13, 3), (10, 20, 240), np.uint8))
        base = self.root / 'test_data' / 'counting'
        (base / 'images').mkdir(parents=True)
        (base / 'ground_truth.json').write_text(json.dumps({'b.png': '6', 'a.png': '1'}))
        for name in ('a.png', 'b.png'):
            cv2.imwrite(str(base / 'images' / name), np.full((9, 13, 3), (10, 20, 240), np.uint8))

    def test_train_val_csv_order_and_rgb_tensor(self):
        for split in ('train', 'val'):
            ds = PatchDataset(self.root, split, size=16)
            self.assertEqual([p.name for p, _ in ds.rows], ['b.png', 'a.png'])
            np.testing.assert_array_equal(ds.targets, [2, 0])
            x, y, i = ds[0]
            self.assertEqual(tuple(x.shape), (3, 16, 16))
            self.assertEqual(x.dtype, torch.float32)
            self.assertTrue(x.is_contiguous())
            np.testing.assert_allclose(x[:, 0, 0].numpy(), np.array([240, 20, 10]) / 255, atol=1e-7)
            self.assertEqual((y, i), (2, 0))

    def test_official_test_json_order_and_integer_labels(self):
        ds = PatchDataset(self.root, 'test')
        self.assertEqual([p.name for p, _ in ds.rows], ['a.png', 'b.png'])
        np.testing.assert_array_equal(ds.targets, [1, 6])

    def test_augmentation_retains_label_and_tensor_contract(self):
        ds = PatchDataset(self.root, 'train', size=16, augment=True)
        with patch('numpy.random.random', return_value=0), patch('numpy.random.randint', return_value=1), \
             patch('numpy.random.uniform', side_effect=[1.2, 10]):
            x, y, i = ds[0]
        self.assertEqual((y, i), (2, 0))
        self.assertEqual(tuple(x.shape), (3, 16, 16))
        self.assertTrue(x.is_contiguous())
        self.assertTrue(torch.isfinite(x).all())
        self.assertGreaterEqual(x.min().item(), 0)
        self.assertLessEqual(x.max().item(), 1)

    def test_policy_filters_train_val_but_preserves_full_officialtest(self):
        policy = {'train_exclude': ['b.png'], 'val_exclude': ['a.png'],
                  'test_clean_include': ['a.png']}
        train = PatchDataset(self.root, 'train', policy=policy)
        val = PatchDataset(self.root, 'val', policy=policy)
        test = PatchDataset(self.root, 'test', policy=policy)
        self.assertEqual([(p.name, y) for p, y in train.rows], [('a.png', 0)])
        self.assertEqual([(p.name, y) for p, y in val.rows], [('b.png', 2)])
        self.assertEqual([(p.name, y) for p, y in test.rows], [('a.png', 1), ('b.png', 6)])
        np.testing.assert_array_equal(train.targets, [0])
        np.testing.assert_array_equal(val.targets, [2])
        self.assertEqual(train[0][1:], (0, 0))
        self.assertEqual(val[0][1:], (2, 0))

    def test_reproducible_audit_cli_and_overwrite_protection(self):
        import contextlib
        import hashlib
        import io
        report, policy = audit_counting(self.root)
        self.assertEqual(report['decoded_pixel_sha256']['n_unique_hashes'], 1)
        self.assertEqual(policy['train_exclude'], ['a.png', 'b.png'])
        self.assertEqual(policy['val_exclude'], ['a.png', 'b.png'])
        self.assertEqual(policy['test_clean_include'], [])
        out = self.root / 'audit'
        with contextlib.redirect_stdout(io.StringIO()):
            audit_main(['--data', str(self.root), '--out', str(out)])
        saved = json.loads((out / 'audit_counting_split_policy.json').read_text())
        self.assertEqual(saved['inputs']['integrity_report_sha256'],
                         hashlib.sha256((out / 'audit_counting_integrity.json').read_bytes()).hexdigest())
        self.assertEqual(saved['counts'], policy['counts'])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            audit_main(['--data', str(self.root), '--out', str(out)])
        self.assertEqual(error.exception.code, 2)

    def test_missing_image_rejected(self):
        (self.root / 'counting/train/images/b.png').unlink()
        with self.assertRaises(FileNotFoundError):
            PatchDataset(self.root)

    def test_out_of_range_count_rejected(self):
        label_file = self.root / 'counting/train/train_ground_truth.txt'
        for y in (-1, 7):
            label_file.write_text(f'Image,count\na.png,{y}\n')
            with self.assertRaises(ValueError):
                PatchDataset(self.root)

    def test_unreadable_image_rejected(self):
        (self.root / 'counting/train/images/b.png').write_bytes(b'not an image')
        ds = PatchDataset(self.root)
        with self.assertRaisesRegex(ValueError, 'Cannot read'):
            ds[0]


class InstalledDatasetTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / 'Apple Dataset/counting/train/train_ground_truth.txt').is_file(), 'Dataset not installed')
    def test_all_split_labels_and_representative_image_contract(self):
        # Only reads labels and one sample per split: no model evaluation.
        for split in ('train', 'val', 'test'):
            with self.subTest(split=split):
                ds = PatchDataset(ROOT / 'Apple Dataset', split, size=24)
                if split == 'test':
                    base = ROOT / 'Apple Dataset/test_data/counting'
                    expected = sorted((name, int(y)) for name, y in json.loads((base / 'ground_truth.json').read_text()).items())
                else:
                    base = ROOT / 'Apple Dataset/counting' / split
                    with (base / f'{split}_ground_truth.txt').open(newline='') as f:
                        expected = [(r['Image'], int(r['count'])) for r in csv.DictReader(f)]
                self.assertEqual([(p.name, y) for p, y in ds.rows], expected)
                self.assertEqual(len({p.name for p, _ in ds.rows}), len(ds))
                self.assertTrue(np.issubdtype(ds.targets.dtype, np.integer))
                self.assertTrue(((ds.targets >= 0) & (ds.targets <= 6)).all())
                x, y, index = ds[len(ds) // 2]
                self.assertEqual(tuple(x.shape), (3, 24, 24))
                self.assertEqual(y, int(ds.targets[index]))
                self.assertTrue(torch.isfinite(x).all())
                self.assertGreaterEqual(x.min().item(), 0)
                self.assertLessEqual(x.max().item(), 1)


class ModelTests(unittest.TestCase):
    def test_small_random_forward_cpu_no_weights_download(self):
        model = PatchCounter(pretrained=False).cpu().eval()
        with torch.inference_mode():
            logits = model(torch.zeros(2, 3, 32, 32))
        self.assertEqual(tuple(logits.shape), (2, 7))
        self.assertEqual(logits.device.type, 'cpu')
        self.assertTrue(torch.isfinite(logits).all())
        np.testing.assert_allclose(model.mean.numpy().ravel(), [.485, .456, .406])
        np.testing.assert_allclose(model.std.numpy().ravel(), [.229, .224, .225])

    def test_probabilities_and_flip_tta_on_synthetic_data_only(self):
        class ToyModel(nn.Module):
            def forward(self, x):
                v = x[:, 0, 0, 0]
                return torch.stack([v, -v, v * 0, v * 0, v * 0, v * 0, v * 0], dim=1)
        x = torch.zeros(3, 3, 4, 4)
        x[:, 0, 0, 0] = torch.tensor([1., 2., 3.])
        x[:, 0, 0, -1] = torch.tensor([4., 5., 6.])
        y = torch.tensor([6, 2, 1])
        loader = DataLoader(TensorDataset(x, y, torch.arange(3)), batch_size=2)
        model = ToyModel()
        for tta in (False, True):
            p, actual = probabilities(model, loader, torch.device('cpu'), tta)
            expected = model(x).softmax(1)
            if tta:
                expected = (expected + model(x.flip(-1)).softmax(1)) / 2
            self.assertEqual(p.shape, (3, 7))
            np.testing.assert_allclose(p, expected.numpy(), atol=1e-7)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            np.testing.assert_array_equal(actual, y.numpy())
            self.assertFalse(model.training)


class HSVTests(unittest.TestCase):
    def test_blank_grayscale_green_blue_are_background(self):
        for color in ((0, 0, 0), (255, 255, 255), (128, 128, 128), (0, 255, 0), (255, 0, 0)):
            with self.subTest(bgr=color):
                count, mask = hsv_count(np.full((96, 96, 3), color, np.uint8))
                self.assertEqual(count, 0)
                self.assertEqual(mask.dtype, np.uint8)
                self.assertEqual(mask.shape, (96, 96))
                self.assertFalse(mask.any())

    def test_separate_red_circles_and_count_cap(self):
        for number in (1, 2, 7):
            im = np.zeros((96, 96, 3), np.uint8)
            centers = [(16, 16), (48, 16), (80, 16), (16, 48), (48, 48), (80, 48), (16, 80)]
            for center in centers[:number]:
                cv2.circle(im, center, 7, (0, 0, 255), -1)
            count, mask = hsv_count(im)
            self.assertEqual(count, min(number, 6))
            self.assertEqual(set(np.unique(mask)), {0, 255})

    def test_hue_wraparound_and_hue_limit(self):
        for hue, expected in ((0, 1), (25, 1), (50, 0), (90, 0), (170, 1)):
            hsv = np.zeros((96, 96, 3), np.uint8)
            cv2.circle(hsv, (48, 48), 12, (hue, 255, 255), -1)
            image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            self.assertEqual(hsv_count(image)[0], expected, f'hue={hue}')
        self.assertEqual(hsv_count(cv2.cvtColor(np.full((96, 96, 3), (50, 255, 255), np.uint8), cv2.COLOR_HSV2BGR), hue_limit=55)[0], 1)

    def test_minimum_area_removes_small_region(self):
        im = np.zeros((96, 96, 3), np.uint8)
        cv2.circle(im, (48, 48), 6, (0, 0, 255), -1)
        self.assertEqual(hsv_count(im, min_area=20)[0], 1)
        count, mask = hsv_count(im, min_area=1000)
        self.assertEqual(count, 0)
        self.assertFalse(mask.any())

    def test_resize_contract(self):
        count, mask = hsv_count(np.zeros((12, 20, 3), np.uint8))
        self.assertEqual(count, 0)
        self.assertEqual(mask.shape, (96, 96))


class AuditAlgorithmTests(unittest.TestCase):
    def test_pixel_hash_includes_shape_and_dtype(self):
        a = np.zeros((2, 3, 3), dtype=np.uint8)
        self.assertEqual(decoded_pixel_sha256(a), decoded_pixel_sha256(a.copy()))
        self.assertNotEqual(decoded_pixel_sha256(a), decoded_pixel_sha256(a.reshape(3, 2, 3)))
        self.assertNotEqual(decoded_pixel_sha256(a), decoded_pixel_sha256(a.astype(np.int8)))

    def test_policy_removal_and_lexicographic_representative(self):
        def entry(split, name, label):
            return {'split': split, 'image': name, 'label': label}
        groups = {
            'tv': [entry('train', 'tv.png', 0), entry('val', 'vv.png', 0)],
            'tt': [entry('train', 'tt.png', 1), entry('officialtest', 'ot.png', 1)],
            'vt': [entry('val', 'vt.png', 1), entry('officialtest', 'ov.png', 1)],
            'train_conflict': [entry('train', 'c1.png', 1), entry('train', 'c2.png', 2)],
            'test_conflict': [entry('officialtest', 'bad1.png', 1), entry('officialtest', 'bad2.png', 2)],
            'test_duplicate': [entry('officialtest', 'z.png', 2), entry('officialtest', 'a.png', 2)],
            'train_unique': [entry('train', 'keep.png', 3)],
            'val_unique': [entry('val', 'keep.png', 4)],
            'test_unique': [entry('officialtest', 'unique.png', 6)],
        }
        records = {split: [x for group in groups.values() for x in group if x['split'] == split]
                   for split in ('train', 'val', 'officialtest')}
        p = build_policy(records, groups)
        self.assertEqual(p['train_exclude'], ['c1.png', 'c2.png', 'tt.png', 'tv.png'])
        self.assertEqual(p['val_exclude'], ['vt.png'])
        self.assertEqual(p['test_clean_include'], ['a.png', 'unique.png'])
        self.assertEqual(p['counts']['train_retained'], 1)
        self.assertEqual(p['counts']['val_retained'], 2)
        self.assertEqual(p['reason_names']['test_duplicate_nonrepresentatives'], ['z.png'])


@unittest.skipUnless((ROOT / 'annotations/audit_counting_split_policy.json').is_file() and
                     (ROOT / 'Apple Dataset/counting/train/train_ground_truth.txt').is_file() and
                     (ROOT / 'Apple Dataset/counting/val/val_ground_truth.txt').is_file() and
                     (ROOT / 'Apple Dataset/test_data/counting/ground_truth.json').is_file(),
                     'Full datasets and frozen policy required for integration checks')
class FrozenSplitPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = json.loads((ROOT / 'annotations/audit_counting_split_policy.json').read_text())
        self.audit = json.loads((ROOT / 'results/20261113_213506_audit/audit_counting_integrity.json').read_text())

    def test_sorted_unique_policy_names_and_counts(self):
        p = self.policy
        for key in ('train_exclude', 'val_exclude', 'test_clean_include', 'test_clean_exclude'):
            self.assertEqual(p[key], sorted(set(p[key])))
        c = p['counts']
        self.assertEqual(len(p['train_exclude']), c['train_excluded'])
        self.assertEqual(len(p['val_exclude']), c['val_excluded'])
        self.assertEqual(len(p['test_clean_include']), c['officialtest_clean_retained'])
        self.assertEqual(len(p['test_clean_exclude']), c['officialtest_clean_excluded'])
        official = json.loads((ROOT / 'Apple Dataset/test_data/counting/ground_truth.json').read_text())
        include, exclude = set(p['test_clean_include']), set(p['test_clean_exclude'])
        self.assertFalse(include & exclude)
        self.assertEqual(include | exclude, set(official))

    def test_no_known_cross_split_duplicates_after_policy(self):
        p = self.policy
        excluded = {'train': set(p['train_exclude']), 'val': set(p['val_exclude'])}
        for group in self.audit['decoded_pixel_sha256']['cross_split_duplicates']:
            retained = {x['split'] for x in group['images']
                        if x['split'] == 'officialtest' or x['image'] not in excluded[x['split']]}
            self.assertLessEqual(len(retained), 1, group['sha256'])
        for group in self.audit['decoded_pixel_sha256']['label_conflicting_duplicates']:
            train = [x for x in group['images'] if x['split'] == 'train']
            if len({x['label'] for x in train}) > 1:
                self.assertTrue(all(x['image'] in excluded['train'] for x in train))

    def test_actual_dataset_policy_counts_and_labels(self):
        for split in ('train', 'val'):
            ds = PatchDataset(ROOT / 'Apple Dataset', split, policy=self.policy)
            self.assertEqual(len(ds), self.policy['counts'][f'{split}_retained'])
            self.assertFalse({p.name for p, _ in ds.rows} & set(self.policy[f'{split}_exclude']))
            self.assertEqual(np.bincount(ds.targets, minlength=7).tolist(),
                             [self.policy['retained_label_histograms'][split][str(i)] for i in range(7)])
        official = PatchDataset(ROOT / 'Apple Dataset', 'test', policy=self.policy)
        self.assertEqual(len(official), self.policy['counts']['officialtest_original'])

    def test_policy_exactly_reproduces_from_audit_and_test_pixels(self):
        from collections import defaultdict
        groups = defaultdict(list)
        # The audit retains every cross-split and every conflicting group.
        for section in ('cross_split_duplicates', 'label_conflicting_duplicates'):
            for group in self.audit['decoded_pixel_sha256'][section]:
                groups[group['sha256']] = [x for x in group['images'] if x['split'] != 'officialtest']
        test = PatchDataset(ROOT / 'Apple Dataset', 'test')
        for path, label in test.rows:
            digest = decoded_pixel_sha256(cv2.imread(str(path)))
            groups[digest].append({'split': 'officialtest', 'image': path.name, 'label': label})
        # Records supply original denominators/histograms; nonproblematic train/val
        # hashes are not needed to reproduce any policy exclusion decisions.
        records = {}
        for split in ('train', 'val', 'officialtest'):
            ds = test if split == 'officialtest' else PatchDataset(ROOT / 'Apple Dataset', split)
            records[split] = [{'split': split, 'image': path.name, 'label': label} for path, label in ds.rows]
        rebuilt = build_policy(records, groups)
        for key in ('train_exclude', 'val_exclude', 'test_clean_include', 'test_clean_exclude',
                    'counts', 'reason_names'):
            self.assertEqual(rebuilt[key], self.policy[key], key)
        self.assertEqual(json.loads(json.dumps(rebuilt['retained_label_histograms'])),
                         self.policy['retained_label_histograms'])

    def test_policy_inputs_are_unchanged(self):
        import hashlib
        self.assertEqual(hashlib.sha256((ROOT / 'results/20261113_213506_audit/audit_counting_integrity.json').read_bytes()).hexdigest(),
                         self.policy['inputs']['integrity_report_sha256'])
        for split, info in self.audit['splits'].items():
            path = ROOT / translate(info['label_file'].replace('\\', '/'))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             self.policy['inputs']['original_label_sha256'][split])


if __name__ == '__main__':
    unittest.main()
