"""CPU-only tiling geometry, cropped instance-ID, and frozen-split safety tests."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from apple_counter.prepare_detection import instance_boxes, sha256
from apple_counter.prepare_tiled import prepare, tile_windows, _boolean


class TileWindowsTests(unittest.TestCase):
    def test_natural_portrait_and_landscape(self):
        self.assertEqual(tile_windows(720, 1280), [(0, 0, 720, 720), (0, 560, 720, 1280)])
        self.assertEqual(tile_windows(1280, 720), [(0, 0, 720, 720), (560, 0, 1280, 720)])

    def test_small_and_equal_inputs_have_one_full_window(self):
        self.assertEqual(tile_windows(25, 10), [(0, 0, 25, 10)])
        self.assertEqual(tile_windows(720, 720), [(0, 0, 720, 720)])
        self.assertEqual(tile_windows(1, 1, 1), [(0, 0, 1, 1)])

    def test_grid_bounds_unique_deterministic_complete_and_row_major(self):
        for width, height, size, overlap in [(19, 31, 10, .22), (31, 19, 10, .22),
                                             (3, 29, 8, .5), (29, 3, 8, 0),
                                             (21, 21, 10, 0), (13, 16, 5, .99),
                                             (30, 20, 10, 0)]:
            with self.subTest(width=width, height=height, size=size, overlap=overlap):
                windows = tile_windows(width, height, size, overlap)
                self.assertEqual(windows, tile_windows(width, height, size, overlap))
                self.assertEqual(windows, sorted(set(windows), key=lambda w: (w[1], w[0])))
                covered = np.zeros((height, width), dtype=bool)
                for x1, y1, x2, y2 in windows:
                    self.assertTrue(0 <= x1 < x2 <= width)
                    self.assertTrue(0 <= y1 < y2 <= height)
                    self.assertEqual(x2 - x1, min(width, size))
                    self.assertEqual(y2 - y1, min(height, size))
                    covered[y1:y2, x1:x2] = True
                self.assertTrue(covered.all())

    def test_invalid_geometry_and_overlap(self):
        for args in [(0, 10), (-1, 10), (10, 0), (10., 10), (True, 10),
                     (10, 10, 0), (10, 10, 2.5), (10, 10, True),
                     (10, 10, 5, -0.1), (10, 10, 5, 1), (10, 10, 5, float('nan')),
                     (10, 10, 5, float('inf')), (10, 10, 5, True)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                tile_windows(*args)

    def test_boolean_cli_values(self):
        for value in ('true', 'TRUE', '1', 'yes'):
            self.assertIs(_boolean(value), True)
        for value in ('false', 'FALSE', '0', 'no'):
            self.assertIs(_boolean(value), False)
        with self.assertRaises(Exception):
            _boolean('sometimes')


class TiledPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='tiled_data_')
        self.root = Path(self.temp.name)
        self.prepared = self.root / 'prepared'
        self.prepared.mkdir()
        self.source = self.root / 'original'
        (self.source / 'images').mkdir(parents=True)
        (self.source / 'masks').mkdir()
        self.out = self.root / 'tiled'
        self.records = []

    def tearDown(self):
        self.temp.cleanup()

    def add_parent(self, name, split, mask, palette=False):
        height, width = mask.shape
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[..., 0] = (np.arange(width)[None, :] * 17 + len(self.records) * 31) % 256
        image[..., 1] = np.arange(height)[:, None] * 13
        image[..., 2] = 30 + len(self.records) * 70
        image_path = self.source / 'images' / name
        mask_path = self.source / 'masks' / name
        Image.fromarray(image).save(image_path)
        if palette:
            im = Image.fromarray(mask.astype(np.uint8)).convert('P')
            im.putpalette([0] * 768)  # Visually all black, IDs still authoritative.
        else:
            im = Image.fromarray(mask)
        im.save(mask_path)
        instances = instance_boxes(mask)
        record = {'filename': name, 'split': split, 'group': split + '_group', 'date': '20260101',
                  'source_image': str(image_path), 'source_mask': str(mask_path),
                  'width': width, 'height': height, 'count': len(instances), 'instances': instances,
                  'image_sha256': sha256(image_path), 'mask_sha256': sha256(mask_path)}
        self.records.append(record)
        return record

    def manifest(self):
        # Deliberately nonexistent held-out files: any accidental open is a failure.
        test = {'filename': 'NEVER_OPEN_TEST.png', 'split': 'test', 'group': 'test_group',
                'source_image': str(self.root / 'NEVER_OPEN_TEST_IMAGE.png'),
                'source_mask': str(self.root / 'NEVER_OPEN_TEST_MASK.png'),
                'image_sha256': 'a' * 64, 'mask_sha256': 'b' * 64,
                'width': 720, 'height': 1280, 'count': 123}
        records = self.records + [test]
        value = {'records': records, 'group_assignments': {'train_group': 'train', 'val_group': 'val', 'test_group': 'test'},
                 'summary': {s: {'images': sum(r['split'] == s for r in records)} for s in ('train', 'val', 'test')}}
        (self.prepared / 'manifest.json').write_text(json.dumps(value), encoding='utf-8')
        return value

    def basic_parents(self, width=6, height=9):
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[0, 0] = 7
        mask[-1, -1] = 7  # One disconnected instance, not two connected components.
        mask[height // 2, width // 2] = 201  # One-pixel, gapped high ID.
        train = self.add_parent('train.png', 'train', mask, palette=True)
        val_mask = np.zeros((height, width), dtype=np.uint16)
        val_mask[1, 1] = 513
        val_mask[-1, -2] = 1000
        val = self.add_parent('val.png', 'val', val_mask)
        self.manifest()
        return train, val

    def test_palette_gapped_ids_disconnected_crop_one_pixel_and_half_open(self):
        self.basic_parents()
        manifest = prepare(self.prepared, self.out, tile_size=6, overlap=.22)
        train = [r for r in manifest['records'] if r['split'] == 'train']
        self.assertEqual(len(train), 3)
        full, first, last = train
        self.assertEqual(full['count'], 2)  # Not max ID=201, not components=3.
        self.assertEqual(full['instances'][0]['xyxy'], [0, 0, 6, 9])
        self.assertEqual(first['window_xyxy'], [0, 0, 6, 6])
        self.assertEqual(last['window_xyxy'], [0, 3, 6, 9])
        self.assertEqual(first['instances'], [
            {'instance_id': 7, 'xyxy': [0, 0, 1, 1], 'area_pixels': 1},
            {'instance_id': 201, 'xyxy': [3, 4, 4, 5], 'area_pixels': 1}])
        self.assertEqual(last['instances'], [
            {'instance_id': 7, 'xyxy': [5, 5, 6, 6], 'area_pixels': 1},
            {'instance_id': 201, 'xyxy': [3, 1, 4, 2], 'area_pixels': 1}])
        vals = np.loadtxt(self.out / first['label'], ndmin=2)
        np.testing.assert_allclose(vals[0], [0, .5/6, .5/6, 1/6, 1/6], atol=1e-9)
        self.assertEqual([b['instance_id'] for b in [r for r in manifest['records'] if r['split'] == 'val'][0]['instances']], [513, 1000])

    def test_mask_crop_does_not_create_phantom_clipped_box(self):
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[0, 0] = mask[7, 7] = 11
        self.add_parent('train.png', 'train', mask)
        self.add_parent('val.png', 'val', np.zeros((8, 8), dtype=np.uint8))
        self.manifest()
        result = prepare(self.prepared, self.out, tile_size=4, overlap=0)
        tiles = [r for r in result['records'] if r['split'] == 'train' and r['kind'] == 'tile']
        self.assertEqual([r['count'] for r in tiles], [1, 0, 0, 1])
        # The original bbox spans all 8x8, but top-right and bottom-left masks contain no fruit.
        self.assertEqual((self.out / tiles[1]['label']).read_text(), '')

    def test_grid_small_parent_no_duplicate_with_full_and_kept_without_full(self):
        self.basic_parents(width=4, height=4)
        full = prepare(self.prepared, self.out, tile_size=6)
        self.assertEqual(len(full['records']), 2)
        self.assertTrue(all(r['kind'] == 'full' for r in full['records']))
        tiles = prepare(self.prepared, self.root / 'tiles_only', tile_size=6, full=False)
        self.assertEqual(len(tiles['records']), 2)
        self.assertTrue(all(r['kind'] == 'tile' for r in tiles['records']))
        self.assertTrue(all(r['window_xyxy'] == [0, 0, 4, 4] for r in tiles['records']))

    def test_output_pixels_exact_and_originals_unchanged(self):
        self.basic_parents()
        before = {Path(r[key]): sha256(Path(r[key])) for r in self.records for key in ('source_image', 'source_mask')}
        parent_bytes = (self.prepared / 'manifest.json').read_bytes()
        result = prepare(self.prepared, self.out, tile_size=6)
        parents = {r['filename']: r for r in self.records}
        for record in result['records']:
            source = parents[record['parentname']]
            with Image.open(source['source_image']) as im:
                expected = np.array(im.convert('RGB').crop(tuple(record['window_xyxy'])))
            with Image.open(self.out / record['image']) as im:
                np.testing.assert_array_equal(np.array(im.convert('RGB')), expected)
            self.assertEqual(record['image_sha256'], sha256(self.out / record['image']))
            self.assertEqual(record['label_sha256'], sha256(self.out / record['label']))
        self.assertEqual({p: sha256(p) for p in before}, before)
        self.assertEqual((self.prepared / 'manifest.json').read_bytes(), parent_bytes)
        self.assertEqual(result['parent_manifest_sha256'], hashlib.sha256(parent_bytes).hexdigest())

    def test_frozen_split_safety_and_no_test_image_mask_access(self):
        self.basic_parents()
        actual_open = Image.open
        actual_hash = sha256
        seen = []
        def guarded_open(path, *args, **kwargs):
            self.assertNotIn('NEVER_OPEN', str(path))
            seen.append(str(path))
            return actual_open(path, *args, **kwargs)
        def guarded_hash(path):
            self.assertNotIn('NEVER_OPEN', str(path))
            return actual_hash(path)
        with patch('apple_counter.prepare_tiled.Image.open', side_effect=guarded_open), \
             patch('apple_counter.prepare_tiled.sha256', side_effect=guarded_hash):
            result = prepare(self.prepared, self.out, tile_size=6)
        self.assertEqual(len(seen), 4)  # Only two selected image+mask pairs.
        self.assertEqual({r['split'] for r in result['records']}, {'train', 'val'})
        self.assertFalse((self.out / 'images/test').exists())
        self.assertFalse((self.out / 'labels/test').exists())
        self.assertNotIn('\ntest:', (self.out / 'data.yaml').read_text())
        for record in result['records']:
            self.assertEqual(record['split'] + '.png', record['parentname'])
            self.assertEqual(record['group'], record['split'] + '_group')
        self.assertEqual(result['summary']['train']['parents'], 1)
        self.assertEqual(result['summary']['val']['parents'], 1)
        self.assertEqual(result['summary']['train']['tiles'], 2)

    def test_immutable_outputs_refuse_overwrite_and_seal_matches(self):
        self.basic_parents()
        result = prepare(self.prepared, self.out, tile_size=6)
        before = (self.out / 'manifest.json').read_bytes()
        self.assertEqual(json.loads(before), result)
        self.assertEqual((self.out / 'manifest.sha256').read_text().split()[0], hashlib.sha256(before).hexdigest())
        with self.assertRaises(FileExistsError):
            prepare(self.prepared, self.out, tile_size=6)
        self.assertEqual((self.out / 'manifest.json').read_bytes(), before)

    def test_existing_empty_output_and_full_false(self):
        self.basic_parents()
        self.out.mkdir()
        result = prepare(self.prepared, self.out, tile_size=6, full=False)
        self.assertEqual(len(result['records']), 4)
        self.assertTrue(all(r['kind'] == 'tile' for r in result['records']))

    def test_reject_changed_source_hash(self):
        self.basic_parents()
        path = Path(self.records[0]['source_mask'])
        Image.fromarray(np.zeros((9, 6), dtype=np.uint8)).save(path)
        with self.assertRaisesRegex(ValueError, 'changed since frozen'):
            prepare(self.prepared, self.out, tile_size=6)
        self.assertFalse((self.out / 'manifest.json').exists())

    def test_reject_group_mismatch_and_cross_split_identity_before_open(self):
        for alteration in ('group', 'path', 'hash'):
            with self.subTest(alteration=alteration):
                self.records = []
                self.basic_parents()
                path = self.prepared / 'manifest.json'
                m = json.loads(path.read_text())
                if alteration == 'group':
                    m['records'][1]['group'] = 'train_group'
                elif alteration == 'path':
                    m['records'][1]['source_image'] = m['records'][0]['source_image']
                else:
                    m['records'][1]['image_sha256'] = m['records'][2]['image_sha256']
                path.write_text(json.dumps(m), encoding='utf-8')
                with patch('apple_counter.prepare_tiled.Image.open') as opened:
                    with self.assertRaises(ValueError):
                        prepare(self.prepared, self.out, tile_size=6)
                    opened.assert_not_called()
                self.assertFalse(self.out.exists())

    def test_reject_nested_output_missing_split_and_invalid_full(self):
        self.basic_parents()
        with self.assertRaises(ValueError):
            prepare(self.prepared, self.prepared / 'nested')
        with self.assertRaises(ValueError):
            prepare(self.prepared, self.out, full='true')
        m = json.loads((self.prepared / 'manifest.json').read_text())
        m['records'] = [r for r in m['records'] if r['split'] != 'val']
        (self.prepared / 'manifest.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, 'Nonempty train and val'):
            prepare(self.prepared, self.out)


if __name__ == '__main__':
    unittest.main()
