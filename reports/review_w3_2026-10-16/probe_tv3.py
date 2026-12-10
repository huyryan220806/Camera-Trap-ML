"""Read-only member-code probes; all mutations and checkpoints use temporary fixtures."""
import argparse
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--tv1', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo, tv1 = args.repo.resolve(), args.tv1.resolve()
    sys.path.insert(0, str(repo))
    import torch
    from PIL import Image
    from src.data.b2_dataset import B2ComparisonDataset, make_b2_loaders
    from src.evaluation.b2_evaluator import compute_classification_metrics
    training = importlib.import_module('scripts.train_b2')
    torch.set_num_threads(2)
    config = json.loads((repo / 'configs/b2_crop_classifier.json').read_text())
    comp = tv1 / 'data/processed/comparison_v1'
    report = {'date': '2026-10-16', 'scope': 'No official training, no test pixels, no member-code edits', 'checks': {}}
    checks = report['checks']
    with tempfile.TemporaryDirectory(prefix='tv3-w3-review-') as name:
        root = Path(name)
        output_paths = lambda folder: {
            'dir': str(folder), 'best_checkpoint': str(folder / 'best_model.pt'),
            'last_checkpoint': str(folder / 'last_model.pt'), 'log_file': str(folder / 'train_log.jsonl'),
            'val_report': str(folder / 'validation_comparison.json'),
            'val_table_md': str(folder / 'validation_comparison.md')}

        # Actual default data config against the real local TV1 snapshot; only output is redirected.
        cfg = copy.deepcopy(config)
        cfg['output'] = output_paths(root / 'official-path-probe')
        training.check_w3_manifest_lock(cfg, tv1)
        with patch.object(training, 'ROOT', tv1):
            try:
                training.run_training(cfg)
            except FileNotFoundError as exc:
                checks['default_path_failure'] = {'gate_passed': True, 'error': str(exc),
                                                 'expected_directory': str(comp),
                                                 'actual_directory': str(tv1 / cfg['data']['dataset_version'])}
            else:
                raise AssertionError('Expected wrong-path failure before model construction')

        # The lock check does not parse or hash any file.
        fake_dir = root / 'fake-lock'
        fake_dir.mkdir()
        fake = {'data': {}}
        for key in ('manifest_train', 'manifest_val', 'class_map', 'provenance'):
            path = fake_dir / (key + '.json')
            path.write_text('{}', encoding='utf-8')
            fake['data'][key] = str(path)
        training.check_w3_manifest_lock(fake, root)
        checks['fake_lock_accepted'] = True

        fixture = root / 'dataset'
        fixture.mkdir()
        image = fixture / 'source.jpg'
        Image.new('RGB', (32, 32), 'red').save(image)
        cmap = fixture / 'class_map.json'
        cmap.write_text(json.dumps({'0': 'sambar', '1': 'silver_pheasant'}))
        manifest = fixture / 'train.jsonl'
        sample = {'image_id': 'a', 'crop_id': 'a_box', 'annotation_id': 'box',
                  'label': 'sambar', 'class_id': 0, 'split': 'train', 'bbox_xyxy': [0, 0, 16, 16],
                  'parent_crop_count': 1, 'sample_weight': 1.0,
                  'quality': {'local_path': 'source.jpg', 'sha256': '0' * 64}}
        def dataset(records, preflight=False):
            manifest.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
            return B2ComparisonDataset('train', manifest, cmap, root=fixture, preflight_hash_check=preflight)
        duplicate = dataset([sample, sample])
        checks['duplicate_crop_accepted'] = {'length': len(duplicate), 'weight_rewritten': duplicate.samples[0]['sample_weight']}
        wrong_label = copy.deepcopy(sample)
        wrong_label.update(crop_id='a_other', class_id=1, label='silver_pheasant')
        mixed = dataset([sample, wrong_label])
        checks['mixed_species_same_image_accepted'] = {'classes': [r['class_id'] for r in mixed.samples]}
        wrong_box = copy.deepcopy(sample)
        wrong_box['bbox_xyxy'] = [100, 100, 116, 116]
        bad = dataset([wrong_box])
        checks['out_of_bounds_crop_accepted'] = {'tensor_shape': list(bad[0]['image'].shape)}
        changed = dataset([sample])
        checks['wrong_source_hash_accepted_by_default'] = list(changed[0]['image'].shape) == [3, 224, 224]
        no_hash = copy.deepcopy(sample)
        no_hash['quality'].pop('sha256')
        checks['preflight_missing_hash_accepted'] = len(dataset([no_hash], preflight=True)) == 1

        loaders = make_b2_loaders(comp, batch_size=32, num_workers=0, root=tv1)
        train = loaders['train']
        seen = [index for batch in train.batch_sampler for index in batch]
        parent_ids = {r['image_id'] for r in train.dataset.samples}
        seen_parents = {train.dataset.samples[i]['image_id'] for i in seen}
        checks['actual_epoch_coverage'] = {
            'train_crops': len(train.dataset), 'seen_crops': len(seen), 'omitted_crops': len(train.dataset) - len(seen),
            'parent_images': len(parent_ids), 'seen_parent_images': len(seen_parents),
            'omitted_parent_images': sorted(parent_ids - seen_parents), 'drop_last': train.drop_last,
            'val_crops': len(loaders['val'].dataset), 'val_parent_images': len(loaders['val'].dataset.get_image_ids())}

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.theta = torch.nn.Parameter(torch.tensor(0.0))
            def forward(self, images):
                return torch.stack((self.theta.expand(len(images)), torch.zeros(len(images))), dim=1)

        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        gradients = []
        original_step = optimizer.step
        def record_step(*a, **kw):
            gradients.append(float(model.theta.grad))
            return original_step(*a, **kw)
        batches = [{'images': torch.zeros(1, 1), 'class_ids': torch.zeros(1, dtype=torch.long),
                    'sample_weights': torch.tensor([weight])} for weight in (0.5, 1.0, 0.5)]
        with patch.object(optimizer, 'step', side_effect=record_step):
            training.train_one_epoch(model, batches, optimizer, None, torch.device('cpu'))
        checks['per_image_weighting_singleton_batches'] = {'gradients_A1_B_A2': gradients,
            'sum_abs_A': abs(gradients[0]) + abs(gradients[2]), 'sum_abs_B': abs(gradients[1]),
            'expected_equal_contribution': True}

        # Control the training/evaluation result to exercise the real artifact orchestration quickly.
        cfg = copy.deepcopy(config)
        artifact_dir = root / 'shared-run'
        artifact_dir.mkdir()
        cfg['output'] = output_paths(artifact_dir)
        for key in ('best_checkpoint', 'last_checkpoint', 'val_report', 'val_table_md'):
            Path(cfg['output'][key]).write_bytes(b'EXISTING_OFFICIAL_ARTIFACT')
        Path(cfg['output']['log_file']).write_text('{"official": true}\n')
        def evaluation(score):
            metrics = compute_classification_metrics([0, 1], [0, 1], 8)
            metrics['macro_f1'] = score
            return {'val_loss': 1.0, 'crop_level': dict(metrics),
                    'image_level': {**metrics, 'total_unique_images': 2}}
        with patch.object(training, 'B2CropClassifier', return_value=TinyModel()), \
             patch.object(training, 'train_one_epoch', return_value=(1.0, 0.5)), \
             patch.object(training, 'evaluate_b2_model', side_effect=[evaluation(0.8), evaluation(0.2)]):
            result = training.run_training(cfg, smoke_test=True)
        best = torch.load(cfg['output']['best_checkpoint'], weights_only=True)
        last = torch.load(cfg['output']['last_checkpoint'], weights_only=True)
        checks['smoke_overwrites_official_artifacts'] = {
            'best_replaced': Path(cfg['output']['best_checkpoint']).read_bytes() != b'EXISTING_OFFICIAL_ARTIFACT',
            'log_rows': lines(Path(cfg['output']['log_file'])),
            'report_has_smoke_marker': any(k in result for k in ('smoke_test', 'synthetic', 'kind')),
            'checkpoint_has_smoke_marker': any(k in best for k in ('smoke_test', 'synthetic', 'kind'))}
        checks['best_epoch_and_last_metrics'] = {'actual_best_epoch': best['epoch'], 'report_best_epoch': result['best_epoch'],
            'last_checkpoint_epoch': last['epoch'], 'last_checkpoint_f1': last['val_metrics']['image_level']['macro_f1'],
            'actual_last_epoch_f1': 0.2}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
