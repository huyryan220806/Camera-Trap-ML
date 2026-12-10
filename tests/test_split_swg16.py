"""SWG-16 balanced location split: synthetic metadata only."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from split_swg16 import SPLITS, assign_locations, build_rows, count_matrix, sample_balanced  # noqa: E402


def synthetic_records(seed=0):
    rng = random.Random(seed)
    records, n = [], 0
    for loc in range(60):
        for label, per_loc in (('rare', 3), ('common', 12)):
            if label == 'rare' and loc >= 40:
                continue
            for seq in range(per_loc // 3 + 1):
                for _ in range(rng.randint(1, 3)):
                    n += 1
                    records.append({'id': f'img{n:05d}', 'file_name': f'f/{n}.jpg', 'seq_id': f's{loc}_{label}_{seq}',
                                    'location': f'loc{loc:02d}', 'country': 'vietnam', 'datetime': None,
                                    'width': 10, 'height': 10, 'label': label, 'sequence_level': 0})
    # A location with only an off-target label must still be assigned a split.
    records.append({'id': 'other1', 'file_name': 'f/o.jpg', 'seq_id': 'so', 'location': 'loc99', 'country': 'lao',
                    'datetime': None, 'width': 10, 'height': 10, 'label': 'other', 'sequence_level': 0})
    return records


class SplitSWG16Tests(unittest.TestCase):
    def test_assignment_meets_quota_and_is_deterministic(self):
        records = synthetic_records()
        classes = ['rare', 'common']
        locations, images, sequences = count_matrix(records, classes)
        self.assertIn('loc99', locations)
        rare_total = images[:, 0].sum()
        quota = np.array([[int(rare_total * .6), 60], [int(rare_total * .15), 15], [int(rare_total * .15), 15]])
        a1, d1 = assign_locations(images, sequences, quota, [.7, .15, .15], seed=1, restarts=2, steps=8000,
                                  min_sequences=2)
        a2, _ = assign_locations(images, sequences, quota, [.7, .15, .15], seed=1, restarts=2, steps=8000,
                                 min_sequences=2)
        np.testing.assert_array_equal(a1, a2)
        for s in range(3):
            self.assertTrue(np.all(images[a1 == s].sum(axis=0) >= quota[s]))
        self.assertEqual(len(a1), len(locations))

    def test_infeasible_quota_raises(self):
        records = synthetic_records()
        locations, images, sequences = count_matrix(records, ['rare', 'common'])
        quota = np.array([[10_000, 1], [1, 1], [1, 1]])
        with self.assertRaises(ValueError):
            assign_locations(images, sequences, quota, [.7, .15, .15], seed=0, restarts=1, steps=500)

    def test_sampler_exact_unique_and_spread(self):
        rows = [{'image_id': f'i{loc}_{k}', 'location': f'L{loc}', 'seq_id': f'L{loc}_{k // 5}'}
                for loc in range(4) for k in range(50)]
        picked = sample_balanced(rows, 20, seed=3)
        self.assertEqual(len(picked), 20)
        self.assertEqual(len({r['image_id'] for r in picked}), 20)
        self.assertEqual(set(Counter(r['location'] for r in picked).values()), {5})
        self.assertEqual(picked, sample_balanced(rows, 20, seed=3))
        with self.assertRaises(ValueError):
            sample_balanced(rows, 201, seed=3)

    def test_rows_location_disjoint_and_balanced(self):
        records = synthetic_records()
        classes = ['rare', 'common']
        locations, images, sequences = count_matrix(records, classes)
        quota = np.array([[30, 60], [8, 15], [8, 15]])
        assign, _ = assign_locations(images, sequences, quota, [.7, .15, .15], seed=2, restarts=2, steps=8000,
                                     min_sequences=2)
        mapping = {loc: SPLITS[int(a)] for loc, a in zip(locations, assign)}
        per_split = {'train': 30, 'val': 8, 'test': 8}
        target = [r for r in records if r['label'] in classes]
        rows = build_rows(target, ['rare'], mapping, per_split, 7, defaultdict(list))
        counts = Counter((r['split'], r['label']) for r in rows)
        self.assertEqual(counts, Counter({('train', 'rare'): 30, ('val', 'rare'): 8, ('test', 'rare'): 8}))
        seen = {}
        for r in rows:
            self.assertEqual(seen.setdefault(r['location'], r['split']), r['split'])
            self.assertEqual(mapping[r['location']], r['split'])


class PatchLinksTests(unittest.TestCase):
    def test_linked_pairs_and_merge(self):
        from patch_swg16_links import linked_pairs, merge_groups
        meta = [('A', 't1', 'public/vn/A/2019/01/x1.jpg', 1, 1), ('B', 't1', 'public/vn/B/2019/01/x1.jpg', 1, 1),
                ('A', 't2', 'public/vn/A/2019/01/x2.jpg', 1, 1), ('B', 't2', 'public/vn/B/2019/01/x2.jpg', 1, 1),
                ('C', 't1', 'public/vn/C/2019/01/x1.jpg', 2, 2)]
        pairs = linked_pairs(meta, 2)
        self.assertEqual(pairs, {('A', 'B'): 2})
        self.assertEqual(merge_groups(pairs, {'A': 'test', 'B': 'train', 'C': 'val'}), {'A': 'train'})
        self.assertEqual(merge_groups(pairs, {'A': 'val', 'B': 'val'}), {})

    def test_refill_restores_quota(self):
        from patch_swg16_links import refill
        records = [{'id': f'{loc}{k}', 'label': 'x', 'location': loc, 'seq_id': f'{loc}{k}', 'file_name': 'f',
                    'country': 'vn', 'datetime': None, 'width': 1, 'height': 1, 'sequence_level': 0}
                   for loc in ('A', 'B', 'C') for k in range(5)]
        mapping = {'A': 'test', 'B': 'test', 'C': 'train'}
        rows = [{'image_id': 'A0', 'label': 'x', 'split': 'test', 'location': 'A', 'class_id': 0},
                {'image_id': 'B0', 'label': 'x', 'split': 'test', 'location': 'B', 'class_id': 0},
                {'image_id': 'C0', 'label': 'x', 'split': 'train', 'location': 'C', 'class_id': 0}]
        out, dropped, added, new_map = refill(rows, {'A': 'train'}, mapping, records, ['x'],
                                              {'train': 1, 'val': 0, 'test': 2}, 1, defaultdict(list))
        self.assertEqual([r['image_id'] for r in dropped], ['A0'])
        self.assertEqual(Counter(r['split'] for r in out), Counter({'test': 2, 'train': 1}))
        self.assertTrue(all(new_map[r['location']] == r['split'] for r in out))
        self.assertEqual(added[0]['location'], 'B')


if __name__ == '__main__':
    unittest.main()
