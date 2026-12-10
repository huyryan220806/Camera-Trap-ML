"""Balanced 16-class SWG split: every location goes to one split, then exactly N images per class/split.

Labels and metadata only; no image bytes, no model scores. Writes a NEW output directory and
refuses to overwrite one that exists.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sqlite3

import numpy as np

from prepare_swg import DB, ROOT
from split_swg import audit_records

SPLITS = ('train', 'val', 'test')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def count_matrix(records, classes):
    """Per-location image and sequence counts for the target classes (other labels give zero rows)."""
    locations = sorted({r['location'] for r in records})
    li = {v: i for i, v in enumerate(locations)}
    ci = {v: i for i, v in enumerate(classes)}
    images = np.zeros((len(locations), len(classes)), dtype=np.int64)
    seqs = defaultdict(set)
    for r in records:
        if r['label'] in ci:
            images[li[r['location']], ci[r['label']]] += 1
            seqs[(r['location'], r['label'])].add(r['seq_id'])
    sequences = np.zeros_like(images)
    for (loc, label), ids in seqs.items():
        sequences[li[loc], ci[label]] = len(ids)
    return locations, images, sequences


def objective(sums, seq_sums, loc_counts, quota, ratios, n_locations, margin, min_sequences):
    """Lower is better. Shortfalls dominate; then margin above quota; then location-share balance."""
    shortfall = np.maximum(quota - sums, 0).sum() + np.maximum(min_sequences - seq_sums, 0).sum()
    spare = np.maximum(margin - sums / quota, 0).sum()
    share = ((loc_counts / n_locations - ratios) ** 2).sum()
    return 1000.0 * shortfall + spare + 100.0 * share


def pin_scarce(images, quota, rng, slack=1.5, slack_images=2, cap_frac=0.25, tries=200):
    """Fix locations of scarce classes (total < slack * required) by randomized subset filling.

    For each scarce class, fill val then test to [quota, quota + slack_images] images, skipping any
    location holding more than cap_frac of that split's quota, so no single camera dominates the
    evaluation. Everything left of that class goes to train. Returns {location_index: split_index}.
    """
    pinned = {}
    required = quota.sum(axis=0)
    for c in np.flatnonzero(images.sum(axis=0) < slack * required):
        for _ in range(tries):
            trial = dict(pinned)
            ok = True
            for s in (1, 2):
                lo, hi = quota[s, c], quota[s, c] + slack_images
                have = sum(images[i, c] for i, a in trial.items() if a == s)
                free = [i for i in np.flatnonzero(images[:, c]) if i not in trial]
                rng.shuffle(free)
                for i in free:
                    if have >= lo:
                        break
                    n = images[i, c]
                    if n <= cap_frac * quota[s, c] and have + n <= hi:
                        trial[int(i)] = s
                        have += n
                if not lo <= have <= hi:
                    ok = False
                    break
            if ok:
                for i in np.flatnonzero(images[:, c]):
                    trial.setdefault(int(i), 0)
                if sum(images[i, c] for i, a in trial.items() if a == 0) >= quota[0, c]:
                    pinned = trial
                    break
        else:
            raise ValueError(f'Could not pin scarce class index {int(c)}')
    return pinned


def assign_locations(images, sequences, quota, ratios, seed, restarts=8, steps=60000, margin=1.5,
                     min_sequences=10):
    """Seeded local search over location->split assignments (3 splits).

    quota: array (3, n_classes) of images required per split; ratios: array (3,) of location shares.
    Scarce classes are first pinned exactly (pin_scarce); the rest is simulated annealing.
    Returns (assignment array of split indices, details dict). Raises if no restart is feasible.
    """
    n_loc = images.shape[0]
    quota = np.asarray(quota, dtype=float)
    ratios = np.asarray(ratios, dtype=float)
    rng = np.random.default_rng(seed)
    best = None
    for restart in range(restarts):
        pinned = pin_scarce(images, quota, rng)
        movable = np.array([i for i in range(n_loc) if i not in pinned])
        assign = rng.choice(3, size=n_loc, p=ratios)
        for i, s in pinned.items():
            assign[i] = s
        sums = np.stack([images[assign == s].sum(axis=0) for s in range(3)]).astype(float)
        seq_sums = np.stack([sequences[assign == s].sum(axis=0) for s in range(3)]).astype(float)
        loc_counts = np.bincount(assign, minlength=3).astype(float)
        score = objective(sums, seq_sums, loc_counts, quota, ratios, n_loc, margin, min_sequences)
        temperature = 2.0
        for step in range(steps):
            i = int(movable[rng.integers(len(movable))])
            old = int(assign[i])
            new = int(rng.integers(2))
            new = new + (new >= old)
            sums[old] -= images[i]; sums[new] += images[i]
            seq_sums[old] -= sequences[i]; seq_sums[new] += sequences[i]
            loc_counts[old] -= 1; loc_counts[new] += 1
            cand = objective(sums, seq_sums, loc_counts, quota, ratios, n_loc, margin, min_sequences)
            if cand <= score or rng.random() < np.exp((score - cand) / temperature):
                assign[i] = new
                score = cand
            else:
                sums[new] -= images[i]; sums[old] += images[i]
                seq_sums[new] -= sequences[i]; seq_sums[old] += sequences[i]
                loc_counts[new] -= 1; loc_counts[old] += 1
            temperature = max(1e-3, temperature * 0.9998)
        feasible = bool(np.all(sums >= quota) and np.all(seq_sums >= min_sequences))
        if feasible and (best is None or score < best[0]):
            best = (score, restart, assign.copy(), len(pinned))
    if best is None:
        raise ValueError('No feasible location split found; do not relax quotas silently.')
    score, restart, assign, n_pinned = best
    return assign, {'objective': float(score), 'chosen_restart_zero_based': restart, 'restarts': restarts,
                    'pinned_locations': n_pinned,
                    'pinning': 'classes with < 1.5x required images: val/test filled to [quota, quota+2] from '
                               'locations holding <= 25% of the split quota; rest of that class to train',
                    'steps': steps, 'seed': seed, 'margin_target': margin,
                    'algorithm': 'seeded PCG64 simulated annealing over location->split; '
                                 'penalize image/sequence shortfall vs quota, then missing margin, then location-share deviation'}


def sample_balanced(rows, n, seed, id_key='image_id'):
    """Pick n rows, spreading over locations first and sequences second (round-robin)."""
    if len(rows) < n:
        raise ValueError(f'Need {n} rows, have {len(rows)}')
    rng = random.Random(seed)
    by_loc = defaultdict(lambda: defaultdict(list))
    for r in sorted(rows, key=lambda r: r[id_key]):
        by_loc[r['location']][r['seq_id']].append(r)
    queues = []
    for loc in sorted(by_loc):
        seq_ids = sorted(by_loc[loc])
        rng.shuffle(seq_ids)
        for s in seq_ids:
            rng.shuffle(by_loc[loc][s])
        # Interleave sequences inside a location: one image per sequence per round.
        order = []
        depth = max(len(by_loc[loc][s]) for s in seq_ids)
        for k in range(depth):
            order.extend(by_loc[loc][s][k] for s in seq_ids if k < len(by_loc[loc][s]))
        queues.append(order)
    rng.shuffle(queues)
    picked = []
    k = 0
    while len(picked) < n:
        for q in queues:
            if k < len(q):
                picked.append(q[k])
                if len(picked) == n:
                    break
        k += 1
    return picked


def eligible_records(conn, config):
    """boxed_eligible filters, plus an explicit allowlist of group-level taxa that
    prepare_swg.label_policy marks 'review_taxonomy' by name pattern. conn needs row_factory=Row."""
    allowed = sorted(config.get('allowed_review_taxonomy', {}))
    marks = ','.join('?' for _ in allowed) or "''"
    query = f"""
        SELECT i.*, l.label, l.sequence_level FROM images i JOIN image_labels l ON i.id = l.image_id
        WHERE i.is_public = 1 AND i.corrupt = 0 AND i.seq_id IS NOT NULL AND i.seq_id != ''
          AND i.location IS NOT NULL AND i.location != '' AND i.width > 0 AND i.height > 0
          AND l.nlabels = 1
          AND (l.label IN (SELECT name FROM categories WHERE policy = 'candidate')
               OR (l.label IN ({marks}) AND l.label IN (SELECT name FROM categories WHERE policy = 'review_taxonomy')))
          AND EXISTS (SELECT 1 FROM boxes b WHERE b.image_id = i.id AND b.status = 'valid' AND b.category_name = l.label)
          AND NOT EXISTS (SELECT 1 FROM boxes b WHERE b.image_id = i.id
                          AND (b.status != 'valid' OR b.category_name != l.label))
        ORDER BY i.id"""
    return [dict(r) for r in conn.execute(query, allowed)]


def to_row(r, label, class_id, split, boxes):
    return {'image_id': r['id'], 'file_name': r['file_name'], 'sequence_id': r['seq_id'],
            'seq_id': r['seq_id'], 'location': r['location'], 'country': r['country'],
            'datetime': r['datetime'], 'width': r['width'], 'height': r['height'],
            'label': label, 'class_id': class_id, 'split': split,
            'image_annotation_sequence_level': bool(r['sequence_level']),
            'boxes': boxes[r['id']],
            'url': 'https://storage.googleapis.com/public-datasets-lila/swg-camera-traps/' + r['file_name']}


def build_rows(records, classes, mapping, quota_by_split, seed, boxes):
    chosen = []
    for ci, label in enumerate(classes):
        for si, split in enumerate(SPLITS):
            pool = [r for r in records if r['label'] == label and mapping[r['location']] == split]
            for r in sample_balanced(pool, quota_by_split[split], seed * 1000 + ci * 10 + si, id_key='id'):
                chosen.append(to_row(r, label, ci, split, boxes))
    chosen.sort(key=lambda r: (SPLITS.index(r['split']), r['class_id'], r['image_id']))
    return chosen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/split_swg16_v1.json')
    parser.add_argument('--output', default='data/processed/swg16_v1')
    args = parser.parse_args(argv)
    config_path = ROOT / args.config
    config = json.loads(config_path.read_text(encoding='utf-8'))
    output = ROOT / args.output
    if output.exists():
        raise SystemExit('Output exists and is frozen. Choose a NEW --output.')
    classes = config['classes']
    quota_by_split = config['images_per_class']
    ratios = [config['location_ratios'][s] for s in SPLITS]

    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    records = eligible_records(conn, config)
    missing = [c for c in classes if not any(r['label'] == c for r in records)]
    if missing:
        raise ValueError(f'Classes with no eligible images: {missing}')
    seq_locations = defaultdict(set)
    for r in records:
        seq_locations[r['seq_id']].add(r['location'])
    if any(len(v) > 1 for v in seq_locations.values()):
        raise ValueError('A sequence spans locations; resolve it before splitting')

    locations, images, sequences = count_matrix(records, classes)
    quota = np.array([[quota_by_split[s]] * len(classes) for s in SPLITS])
    search = config['search']
    assign, details = assign_locations(images, sequences, quota, ratios, config['seed'],
                                       search['restarts'], search['steps'], search['margin_target'],
                                       config['min_sequences'])
    mapping = {loc: SPLITS[int(a)] for loc, a in zip(locations, assign)}

    boxes = defaultdict(list)
    for b in conn.execute("SELECT * FROM boxes WHERE status='valid' ORDER BY id"):
        boxes[b['image_id']].append({'annotation_id': b['id'], 'label': b['category_name'],
                                     'bbox_xywh': json.loads(b['bbox'])})
    target = [r for r in records if r['label'] in set(classes)]
    rows = build_rows(target, classes, mapping, quota_by_split, config['seed'], boxes)
    audit = audit_records(rows)
    if not audit['metadata_leakage_check_passed']:
        raise ValueError(audit)

    available = {label: {split: int(images[assign == si, ci].sum()) for si, split in enumerate(SPLITS)}
                 for ci, label in enumerate(classes)}
    stats = []
    for label in classes:
        for split in SPLITS:
            g = [r for r in rows if r['label'] == label and r['split'] == split]
            stats.append({'label': label, 'split': split, 'images': len(g), 'available': available[label][split],
                          'sequences': len({r['seq_id'] for r in g}), 'locations': len({r['location'] for r in g}),
                          'boxes': sum(len(r['boxes']) for r in g)})

    output.mkdir(parents=True)

    def write_json(name, obj):
        (output / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

    def write_lines(name, items):
        with (output / name).open('w', encoding='utf-8', newline='\n') as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n')

    write_lines('manifest.jsonl', rows)
    for split in SPLITS:
        write_lines(split + '.jsonl', [r for r in rows if r['split'] == split])
    write_json('class_map.json', {str(i): label for i, label in enumerate(classes)})
    write_json('location_split.json', dict(sorted(mapping.items())))
    write_json('split_statistics.json', stats)
    write_json('audit.json', audit)
    write_json('provenance.json', {
        'config_path': args.config, 'config_sha256': digest(config_path), 'config': config,
        'split_search': details, 'location_counts': dict(Counter(mapping.values())),
        'sources': json.loads((ROOT / 'data/raw/sources.json').read_text()),
        'db_sha256_note': 'swg.sqlite is not hashed (WAL-backed, large); boxed_eligible view is the selection source',
        'manifest_sha256': digest(output / 'manifest.jsonl'),
        'files_sha256': {s + '.jsonl': digest(output / (s + '.jsonl')) for s in SPLITS},
        'script_sha256': digest(Path(__file__)), 'numpy_version': np.__version__,
        'test_policy': 'test split used only for final scoring; thresholds and temperatures chosen on val',
    })
    print(json.dumps({'audit': audit, 'split_images': dict(Counter(r['split'] for r in rows)),
                      'location_counts': dict(Counter(mapping.values())),
                      'tightest': sorted(stats, key=lambda s: s['available'] / quota_by_split[s['split']])[:6]},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
