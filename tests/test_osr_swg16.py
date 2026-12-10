"""SWG-16 open-set pool: synthetic metadata only."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from osr_swg16 import level_map, select  # noqa: E402


CONFIG = {'levels': {'near': {'species': {'a': ''}}, 'far': {'species': {'b': ''}}},
          'excluded_ambiguous': ['unidentified_x']}


class OSRTests(unittest.TestCase):
    def test_level_map_rejects_overlap(self):
        self.assertEqual(level_map(CONFIG, ['k']), {'a': 'near', 'b': 'far'})
        with self.assertRaises(ValueError):
            level_map(CONFIG, ['a'])
        bad = {'levels': {'near': {'species': {'a': ''}}, 'far': {'species': {'a': ''}}}, 'excluded_ambiguous': []}
        with self.assertRaises(ValueError):
            level_map(bad, [])
        excl = {'levels': {'near': {'species': {'unidentified_x': ''}}}, 'excluded_ambiguous': ['unidentified_x']}
        with self.assertRaises(ValueError):
            level_map(excl, [])

    def test_select_only_test_locations_and_caps(self):
        records = [{'id': f'{sp}{loc}{k}', 'label': sp, 'location': f'L{loc}', 'seq_id': f'{sp}{loc}{k // 2}'}
                   for sp in 'ab' for loc in range(6) for k in range(10)]
        picked = select(records, {'a': 'near', 'b': 'far'}, {'L0', 'L1', 'L2'}, {'b': 5}, 12, seed=1)
        self.assertTrue(all(r['location'] in {'L0', 'L1', 'L2'} for _, r in picked))
        counts = {}
        for sp, _ in picked:
            counts[sp] = counts.get(sp, 0) + 1
        self.assertEqual(counts, {'a': 12, 'b': 5})
        self.assertEqual(picked, select(records, {'a': 'near', 'b': 'far'}, {'L0', 'L1', 'L2'}, {'b': 5}, 12, seed=1))


if __name__ == '__main__':
    unittest.main()
