"""Download SWG-16 or its open-set pool, reusing download_subset's verified, resumable downloader.

Only the source check differs: the manifest must match the SHA-256 frozen in its own provenance.json.
  python scripts/download_swg16.py --set swg16
  python scripts/download_swg16.py --set osr
"""
import argparse
from pathlib import Path
import sys

import download_subset as d

SETS = {
    'swg16': ('data/processed/swg16_v1', 'data/images/swg16_v1', 'data/interim/download_swg16_v1'),
    'osr': ('data/processed/swg16_osr_v1', 'data/images/swg16_osr_v1', 'data/interim/download_swg16_osr_v1'),
    # v1_1 (duplicate-import locations merged) reuses the v1 image folders; seed its state with the
    # v1 receipts (--seed-from) so files are re-verified by SHA-256 and reused instead of refetched.
    'swg16_v1_1': ('data/processed/swg16_v1_1', 'data/images/swg16_v1', 'data/interim/download_swg16_v1_1'),
    'osr_v1_1': ('data/processed/swg16_osr_v1_1', 'data/images/swg16_osr_v1', 'data/interim/download_swg16_osr_v1_1'),
}
SEED_FROM = {'swg16_v1_1': 'swg16', 'osr_v1_1': 'osr'}


def frozen_loader(source):
    """Build a load_source replacement bound to one frozen manifest."""
    def load_source(path=source):
        path = Path(path).resolve()
        if path != Path(source).resolve():
            raise ValueError('Source must be the frozen manifest for this set')
        provenance = d.load_json(path.parent / 'provenance.json')
        if d.sha256(path) != provenance['manifest_sha256']:
            raise ValueError('Frozen manifest checksum changed: ' + str(path))
        rows = d.read_rows(path)
        if not rows or len({r['image_id'] for r in rows}) != len(rows):
            raise ValueError('Source is empty or has repeated image IDs')
        if len({r['file_name'] for r in rows}) != len(rows):
            raise ValueError('Repeated source file path')
        for row in rows:
            if row['split'] not in d.SPLITS:
                raise ValueError('Unknown split')
            d.safe_image_path(d.DEFAULT_IMAGES, row)
        return rows
    return load_source


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--set', choices=sorted(SETS), required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--attempts', type=int, default=3)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args(argv)
    manifest_dir, images, state = (d.ROOT / p for p in SETS[args.set])
    source = manifest_dir / 'manifest.jsonl'
    d.load_source = frozen_loader(source)
    if args.set in SEED_FROM and not (state / 'records').exists():
        old = d.ROOT / SETS[SEED_FROM[args.set]][2] / 'records'
        (state / 'records').mkdir(parents=True)
        for f in old.glob('*.json'):
            (state / 'records' / f.name).write_bytes(f.read_bytes())
    forwarded = ['--source', str(source), '--images', str(images), '--state', str(state),
                 '--log', str(state / 'download_events.jsonl'),
                 '--workers', str(args.workers), '--attempts', str(args.attempts)]
    if args.limit:
        forwarded += ['--limit', str(args.limit)]
    return d.main(forwarded)


if __name__ == '__main__':
    sys.exit(main())
