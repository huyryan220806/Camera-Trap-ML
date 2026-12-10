"""Probe TV2 contract compatibility. Synthetic adapter receipts are never approvals."""
import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--tv1', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo, tv1 = args.repo.resolve(), args.tv1.resolve()
    sys.path.insert(0, str(repo))
    from src.training.b1_gate import GateError, official_gate, verify_data, protocol_settings
    from src.training.run_artifacts import file_sha256
    config = json.loads((repo / 'configs/b1.yaml').read_text())
    report = {'date': '2026-10-16', 'scope': 'No training, no test rows/pixels; temporary synthetic structural adapters only', 'checks': {}}
    checks = report['checks']
    try:
        official_gate(config, repo)
    except GateError as exc:
        checks['default_official_gate'] = str(exc)
    checks['proposed_comparison_unit'] = protocol_settings(config)['comparison_unit']
    parent = tv1 / 'outputs/review_w3'
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='tv2-contract-', dir=parent) as temporary:
        temporary = Path(temporary)
        def entry(path):
            return {'path': path.relative_to(tv1).as_posix(), 'sha256': file_sha256(path)}
        # These booleans exercise later structural checks, not a claim of approval/box review.
        quality = temporary / 'synthetic_gate_fixture.json'
        quality.write_text(json.dumps(dict.fromkeys(('all_split_location_disjoint', 'all_split_sequence_disjoint',
            'all_split_content_disjoint', 'source_membership_verified', 'box_review_passed'), True)))
        files = {'quality_audit': entry(quality), 'excluded': entry(tv1 / 'data/processed/comparison_v1/excluded.jsonl'),
                 'class_map': entry(tv1 / 'data/processed/comparison_v1/class_map.json')}
        for split in ('train', 'val'):
            files[split] = entry(tv1 / f'data/processed/comparison_v1/{split}.jsonl')
            files['source_' + split] = entry(tv1 / f'data/processed/v2/{split}.jsonl')
            files['crop_' + split] = entry(tv1 / f'data/processed/comparison_v1/b2/{split}.jsonl')
        receipt = {'files': files}
        def outcome(value):
            try:
                verify_data(value, tv1, tv1 / 'data/images/swg_pilot_v2', 8, inspect=False)
            except GateError as exc:
                return str(exc)
            return 'accepted'
        checks['actual_crop_spec_rejected'] = outcome(receipt)
        adapted = copy.deepcopy(receipt)
        counts = {}
        for split in ('train', 'val'):
            source = tv1 / f'data/processed/comparison_v1/b2/{split}.jsonl'
            rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
            counts[split] = {'crops': len(rows), 'parents': len({r['image_id'] for r in rows})}
            # Only format placeholders to reach the next check; no artifact is claimed as a real crop.
            for row in rows:
                row.update(source_url=row['url'], sha256='0' * 64, file_path='SYNTHETIC_UNREAD_PLACEHOLDER.jpg')
            path = temporary / (split + '.jsonl')
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            adapted['files']['crop_' + split] = entry(path)
        checks['legacy_fields_added_still_rejects_multiple_crops'] = outcome(adapted)
        checks['actual_snapshot_counts'] = counts
        b1view = copy.deepcopy(receipt)
        b1view['files']['train'] = entry(tv1 / 'data/processed/comparison_v1/b1/train.jsonl')
        checks['b1_view_vs_original_source_equality'] = outcome(b1view)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
