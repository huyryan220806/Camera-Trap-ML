"""Merge SWG locations that are duplicate imports of one camera, then refill quotas.

SWG has location pairs whose images share (datetime, yyyy/mm/file name, width, height); e.g.
loc_0841/loc_0863 share 449 of 527 images. Such pairs must sit in one split. Linked groups that span
splits are moved to 'train' (or to the first split in train/val/test order present in the group).
Rows in moved locations are dropped and refilled from the same class and split with the same
round-robin sampler. Writes a NEW directory; the parent stays frozen.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3

from prepare_swg import DB, ROOT
from split_swg import audit_records
from split_swg16 import SPLITS, eligible_records, sample_balanced, to_row


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def linked_pairs(rows, min_shared):
    """rows: (location, datetime, file_name, width, height). Returns {(a, b): shared} with a < b."""
    key = defaultdict(set)
    for loc, dt, fn, w, h in rows:
        if dt and loc:
            key[(dt, '/'.join(fn.split('/')[3:]), w, h)].add(loc)
    pairs = Counter()
    for locs in key.values():
        locs = sorted(locs)
        for i, a in enumerate(locs):
            for b in locs[i + 1:]:
                pairs[(a, b)] += 1
    return {p: n for p, n in pairs.items() if n >= min_shared}


def merge_groups(pairs, mapping):
    """Union-find over linked pairs; return {location: new_split} for groups spanning splits."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups = defaultdict(set)
    for x in list(parent):
        groups[find(x)].add(x)
    moves = {}
    for members in groups.values():
        splits = {mapping[m] for m in members if m in mapping}
        if len(splits) > 1:
            target = next(s for s in SPLITS if s in splits)
            for m in members:
                if m in mapping and mapping[m] != target:
                    moves[m] = target
    return moves


def refill(rows, moves, mapping, records, classes, quota, seed, boxes):
    """Drop rows in moved locations and refill each (class, split) deficit."""
    new_map = {**mapping, **moves}
    kept = [r for r in rows if r['location'] not in moves]
    dropped = [r for r in rows if r['location'] in moves]
    used = {r['image_id'] for r in rows}
    added = []
    have = Counter((r['label'], r['split']) for r in kept)
    for ci, label in enumerate(classes):
        for si, split in enumerate(SPLITS):
            need = quota[split] - have[(label, split)]
            if need <= 0:
                continue
            pool = [r for r in records if r['label'] == label and new_map.get(r['location']) == split
                    and r['id'] not in used]
            for r in sample_balanced(pool, need, seed * 1000 + 500 + ci * 10 + si, id_key='id'):
                added.append(to_row(r, label, ci, split, boxes))
    out = kept + added
    out.sort(key=lambda r: (SPLITS.index(r['split']), r['class_id'], r['image_id']))
    return out, dropped, added, new_map


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', default='data/processed/swg16_v1')
    parser.add_argument('--output', default='data/processed/swg16_v1_1')
    parser.add_argument('--min-shared', type=int, default=3)
    args = parser.parse_args(argv)
    parent, output = ROOT / args.parent, ROOT / args.output
    if output.exists():
        raise SystemExit('Output exists and is frozen. Choose a NEW --output.')
    prov = json.loads((parent / 'provenance.json').read_text(encoding='utf-8'))
    if digest(parent / 'manifest.jsonl') != prov['manifest_sha256']:
        raise ValueError('Parent manifest changed since it was frozen')
    config = prov['config']
    classes = config['classes']
    quota = config['images_per_class']
    mapping = json.loads((parent / 'location_split.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (parent / 'manifest.jsonl').open(encoding='utf-8')]

    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    meta = conn.execute('SELECT location, datetime, file_name, width, height FROM images').fetchall()
    pairs = linked_pairs([tuple(m) for m in meta], args.min_shared)
    moves = merge_groups(pairs, mapping)
    records = eligible_records(conn, config)
    boxes = defaultdict(list)
    for b in conn.execute("SELECT * FROM boxes WHERE status='valid' ORDER BY id"):
        boxes[b['image_id']].append({'annotation_id': b['id'], 'label': b['category_name'],
                                     'bbox_xywh': json.loads(b['bbox'])})
    out, dropped, added, new_map = refill(rows, moves, mapping, records, classes, quota, config['seed'], boxes)

    counts = Counter((r['label'], r['split']) for r in out)
    bad = {k: v for k, v in counts.items() if v != quota[k[1]]}
    if bad or len(counts) != len(classes) * len(SPLITS):
        raise ValueError(f'Quota not met after refill: {bad}')
    for a, b in pairs:
        if a in new_map and b in new_map and new_map[a] != new_map[b]:
            raise ValueError(f'Linked locations still split: {a} {b}')
    audit = audit_records(out)
    if not audit['metadata_leakage_check_passed']:
        raise ValueError(audit)

    stats = []
    for label in classes:
        for split in SPLITS:
            g = [r for r in out if r['label'] == label and r['split'] == split]
            stats.append({'label': label, 'split': split, 'images': len(g),
                          'sequences': len({r['seq_id'] for r in g}), 'locations': len({r['location'] for r in g}),
                          'boxes': sum(len(r['boxes']) for r in g)})
    output.mkdir(parents=True)

    def write_json(name, obj):
        (output / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

    def write_lines(name, items):
        with (output / name).open('w', encoding='utf-8', newline='\n') as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n')

    write_lines('manifest.jsonl', out)
    for split in SPLITS:
        write_lines(split + '.jsonl', [r for r in out if r['split'] == split])
    (output / 'class_map.json').write_bytes((parent / 'class_map.json').read_bytes())
    write_json('location_split.json', dict(sorted(new_map.items())))
    write_json('split_statistics.json', stats)
    write_json('audit.json', audit)
    write_json('linked_locations.json', {
        'rule': f'pairs sharing >= {args.min_shared} images by (datetime, yyyy/mm/file, width, height)',
        'pairs': [{'a': a, 'b': b, 'shared': n, 'split_a': mapping.get(a), 'split_b': mapping.get(b)}
                  for (a, b), n in sorted(pairs.items(), key=lambda x: -x[1])],
        'moves': moves,
        'dropped': [{'image_id': r['image_id'], 'label': r['label'], 'split': r['split'], 'location': r['location']}
                    for r in dropped],
        'added': [{'image_id': r['image_id'], 'label': r['label'], 'split': r['split'], 'location': r['location']}
                  for r in added]})
    write_json('provenance.json', {
        'dataset_version': Path(args.output).name, 'config': config,
        'parent': args.parent, 'parent_manifest_sha256': prov['manifest_sha256'],
        'change': 'merge duplicate-import locations into one split; refill dropped rows',
        'manifest_sha256': digest(output / 'manifest.jsonl'),
        'files_sha256': {s + '.jsonl': digest(output / (s + '.jsonl')) for s in SPLITS},
        'script_sha256': {'patch_swg16_links.py': digest(Path(__file__)),
                          'split_swg16.py': digest(Path(__file__).with_name('split_swg16.py'))},
        'location_counts': dict(Counter(new_map.values())),
        'test_policy': prov.get('test_policy')})
    print(json.dumps({'pairs': len(pairs), 'moves': moves, 'dropped': len(dropped), 'added': len(added),
                      'audit_passed': audit['metadata_leakage_check_passed'],
                      'location_counts': dict(Counter(new_map.values()))}, indent=1))


if __name__ == '__main__':
    main()
