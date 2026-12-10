"""Open-set (unknown species) pool for SWG-16: test locations only, labels and metadata only.

Writes a NEW output directory; refuses to overwrite.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3

from prepare_swg import DB, ROOT
from split_swg import audit_records
from split_swg16 import sample_balanced


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def level_map(config, known):
    """species -> level; rejects overlaps with known classes, excluded labels, or between levels."""
    mapping = {}
    for level, spec in config['levels'].items():
        for species in spec['species']:
            if species in mapping:
                raise ValueError(f'{species} listed in two levels')
            mapping[species] = level
    bad = set(mapping) & (set(known) | set(config['excluded_ambiguous']))
    if bad:
        raise ValueError(f'Unknown pool overlaps known/excluded labels: {sorted(bad)}')
    return mapping


def select(records, levels, test_locations, caps, default_cap, seed):
    rows = []
    for i, species in enumerate(sorted(levels)):
        pool = [r for r in records if r['label'] == species and r['location'] in test_locations]
        if not pool:
            continue
        n = min(len(pool), caps.get(species, default_cap))
        rows.extend((species, r) for r in sample_balanced(pool, n, seed * 1000 + i, id_key='id'))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/osr_swg16_v1.json')
    parser.add_argument('--output', default='data/processed/swg16_osr_v1')
    args = parser.parse_args(argv)
    config_path = ROOT / args.config
    config = json.loads(config_path.read_text(encoding='utf-8'))
    output = ROOT / args.output
    if output.exists():
        raise SystemExit('Output exists and is frozen. Choose a NEW --output.')
    parent = ROOT / config['parent']
    parent_prov = json.loads((parent / 'provenance.json').read_text(encoding='utf-8'))
    if digest(parent / 'manifest.jsonl') != parent_prov['manifest_sha256']:
        raise ValueError('Parent swg16 manifest changed since it was frozen')
    known = list(json.loads((parent / 'class_map.json').read_text(encoding='utf-8')).values())
    location_split = json.loads((parent / 'location_split.json').read_text(encoding='utf-8'))
    test_locations = {loc for loc, s in location_split.items() if s == config['split']}
    levels = level_map(config, known)

    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    marks = ','.join('?' for _ in levels)
    records = [dict(r) for r in conn.execute(f"""
        SELECT i.*, l.label, l.sequence_level FROM images i JOIN image_labels l ON i.id = l.image_id
        WHERE i.is_public = 1 AND i.corrupt = 0 AND i.seq_id IS NOT NULL AND i.seq_id != ''
          AND i.location IS NOT NULL AND i.location != '' AND i.width > 0 AND i.height > 0
          AND l.nlabels = 1 AND l.label IN ({marks})
          AND EXISTS (SELECT 1 FROM boxes b WHERE b.image_id = i.id AND b.status = 'valid' AND b.category_name = l.label)
          AND NOT EXISTS (SELECT 1 FROM boxes b WHERE b.image_id = i.id
                          AND (b.status != 'valid' OR b.category_name != l.label))
        ORDER BY i.id""", sorted(levels))]
    boxes = defaultdict(list)
    for b in conn.execute("SELECT * FROM boxes WHERE status='valid' ORDER BY id"):
        boxes[b['image_id']].append({'annotation_id': b['id'], 'label': b['category_name'],
                                     'bbox_xywh': json.loads(b['bbox'])})

    picked = select(records, levels, test_locations, config['caps'], config['default_cap'], config['seed'])
    rows = [{'image_id': r['id'], 'file_name': r['file_name'], 'sequence_id': r['seq_id'], 'seq_id': r['seq_id'],
             'location': r['location'], 'country': r['country'], 'datetime': r['datetime'],
             'width': r['width'], 'height': r['height'], 'label': species, 'class_id': -1,
             'osr_level': levels[species], 'split': config['split'],
             'image_annotation_sequence_level': bool(r['sequence_level']), 'boxes': boxes[r['id']],
             'url': 'https://storage.googleapis.com/public-datasets-lila/swg-camera-traps/' + r['file_name']}
            for species, r in picked]
    rows.sort(key=lambda r: (r['osr_level'], r['label'], r['image_id']))
    if any(r['location'] not in test_locations for r in rows):
        raise ValueError('Unknown row outside test locations')
    parent_ids = {json.loads(line)['image_id'] for line in (parent / 'manifest.jsonl').open(encoding='utf-8')}
    if parent_ids & {r['image_id'] for r in rows}:
        raise ValueError('Unknown pool shares images with swg16')
    audit = audit_records(rows)
    if not audit['metadata_leakage_check_passed']:
        raise ValueError(audit)

    stats = []
    for species in sorted({r['label'] for r in rows}):
        g = [r for r in rows if r['label'] == species]
        avail = sum(1 for r in records if r['label'] == species and r['location'] in test_locations)
        stats.append({'label': species, 'level': levels[species], 'images': len(g), 'available': avail,
                      'sequences': len({r['seq_id'] for r in g}), 'locations': len({r['location'] for r in g})})
    by_level = {lv: {'images': sum(s['images'] for s in stats if s['level'] == lv),
                     'species': sum(1 for s in stats if s['level'] == lv),
                     'locations': len({r['location'] for r in rows if r['osr_level'] == lv})}
                for lv in config['levels']}

    output.mkdir(parents=True)
    with (output / 'manifest.jsonl').open('w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n')

    def write_json(name, obj):
        (output / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

    write_json('statistics.json', {'by_level': by_level, 'by_species': stats})
    write_json('audit.json', audit)
    write_json('provenance.json', {
        'config_path': args.config, 'config_sha256': digest(config_path), 'config': config,
        'parent_manifest_sha256': parent_prov['manifest_sha256'],
        'manifest_sha256': digest(output / 'manifest.jsonl'), 'script_sha256': digest(Path(__file__)),
        'test_locations': len(test_locations),
        'use_policy': 'evaluation only; never used to fit, select thresholds or tune any model'})
    print(json.dumps({'rows': len(rows), 'by_level': by_level, 'audit_passed': audit['metadata_leakage_check_passed'],
                      'by_species': [(s['label'], s['level'], s['images'], s['locations']) for s in stats]},
                     indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
