"""Separate post-W6 linear probe: preflight, train-only smoke, train, reload, package.

All GPU execution is explicit. No W6 registry/ledger writes or Test access.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from src.training import post_w6_r7 as r
from src.training import dino_probe as w5
from src.training import dino_w6 as w6

BASE = ROOT / 'outputs/post_w6_r7'
RUN = BASE / 'runs' / r.CONFIG['experiment_id']
SMOKE = BASE / 'smoke01'
CONFIG = ROOT / 'configs/post_w6/R7.json'
PROTOCOL = ROOT / 'configs/post_w6/R7.protocol.json'
R0 = ROOT / 'outputs/tv3_w5/runs/DINOv3_LP_run01/best_model.pt'
REPO = ROOT / 'outputs/tv3_w5/vendor/dinov3'
DATA_REVIEW = ROOT / 'experiments/w6/tv3_R6_3h.approved.json'
R6_VAL = ROOT / 'outputs/tv3_w6/runs/R6_attempt01/validation.json'
R6_VAL_SHA = '0371900a5a743daf755b254d3b2b3e08ffd78d7160fb6b25b7322094bd228226'


def emit(value):
    print(json.dumps(value, indent=2, ensure_ascii=False), flush=True)


def fresh(path):
    w5.require(not path.exists(), 'Output exists; preserve it: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def context(source_commit=None):
    c = w5.read_json(CONFIG)
    r.validate(c)
    protocol = w5.read_json(PROTOCOL)
    w5.require(protocol['experiment_id'] == c['experiment_id'] and
        protocol['budget'] == c['budget'] and protocol['official_test_allowed'] is False and
        protocol['w6_attempts_added'] == 0, 'Post-W6 protocol mismatch')
    runtime = w6.configure_runtime(c)
    w5.require(w6.digest(runtime) == c['runtime']['expected_sha256'], 'Runtime changed; stop and review')
    source = r.sources(commit=source_commit)
    w5.require(w5.sha(R0) == w6.R0_SHA and w5.git_revision(REPO) == w6.VENDOR, 'R0/vendor changed')
    w5.require(w5.sha(R6_VAL) == R6_VAL_SHA, 'Accepted R6 validation reference changed')
    # Only the accepted DATA review is reused. W6 training approval is not reused.
    review = w5.read_json(DATA_REVIEW)
    rows, cmap, gate = w6.read_data(c, review)
    counts = {s: dict(images=len(w5.groups_for(v)), crops=len(v)) for s, v in rows.items()}
    w5.require(counts == dict(train=dict(images=4246, crops=4729), val=dict(images=600, crops=680)), 'Unexpected data counts')
    binding = dict(config_sha256=w6.digest(c), config_file_sha256=w5.sha(CONFIG),
        protocol_sha256=w5.sha(PROTOCOL), source_index=source, runtime=runtime,
        runtime_sha256=w6.digest(runtime), data=gate, counts=counts,
        ordered_rows_sha256={s: w6.digest(v) for s, v in rows.items()},
        class_map_sha256=w6.digest(cmap), init_checkpoint_sha256=w6.R0_SHA,
        r6_validation_sha256=R6_VAL_SHA)
    return c, rows, cmap, binding


def check_smoke(receipt, binding):
    w5.require(receipt.get('status') == 'PASS' and receipt.get('binding') == binding and
        receipt.get('official_training') is False and receipt.get('validation_inference') is False and
        receipt.get('test_opened') is False and receipt.get('resume_exact') is True and
        receipt.get('backbone_unchanged') is True and receipt.get('strict_roundtrip') is True,
        'Need matching train-only smoke PASS before training')


def preflight(args):
    path = fresh(Path(args.output))
    c, rows, _, binding = context()
    verified = w6.verify_pixels([v for split in rows.values() for v in split])
    ledger = w5.read_json(BASE / 'usage.json') if (BASE / 'usage.json').exists() else dict(sessions=[])
    total = r.usage_total(ledger)
    value = dict(status='PASS', experiment_id=c['experiment_id'], binding=binding,
        verified_source_images=verified, post_w6_gpu_hours=total / 3600,
        training_attempt_started=any(s['kind'] == 'train' for s in ledger['sessions']),
        official_training=False, model_forward=False, test_opened=False, command=sys.argv)
    r.json_out(path, value)
    emit(value)


def smoke(args):
    w5.require(not SMOKE.exists(), 'Smoke directory exists; preserve it and review')
    c, rows, cmap, binding = context()
    groups = sorted(w5.groups_for(rows['train']), key=lambda g: -len(g))[:c['parent_batch'] + 3]
    selected = [rows['train'][i] for g in groups for i in g]
    w5.require(len(groups) == 35 and max(map(len, groups)) > 1, 'Need partial/multi-crop smoke batch')
    w6.verify_pixels(selected)
    report = dict(status='RUNNING', binding=binding, command=sys.argv,
        official_training=False, validation_inference=False, test_opened=False,
        scope='Train-only subset used for BOTH synthetic fit/eval roles; no validation image decoded',
        parent_count=len(groups), crop_count=len(selected), crop_ids=[x['crop_id'] for x in selected])
    SMOKE.mkdir(parents=True)
    try:
        with r.gpu_session('smoke', args.booking, BASE) as (tick, hours):
            backbone, saved_map, _ = r.backbone_from_r0(R0, REPO, 'cuda')
            w5.require(cmap == saved_map, 'R0 class mapping changed')
            initial = w6.cpu_state(backbone)
            x = r.extract_features(backbone, c, selected, 'cuda', tick)
            features, subset = dict(train=x, val=x), dict(train=selected, val=selected)
            full = r.fit_head(r.new_head(c, 'cuda'), c, features, subset, cmap,
                SMOKE / 'full', binding, 'cuda', tick, hours, stop_after=2)
            r.fit_head(r.new_head(c, 'cuda'), c, features, subset, cmap,
                SMOKE / 'resumed', binding, 'cuda', tick, hours, stop_after=1)
            resumed = r.fit_head(r.new_head(c, 'cuda'), c, features, subset, cmap,
                SMOKE / 'resumed', binding, 'cuda', tick, hours, resume=True, stop_after=2)
            equal = all(r.state_equal(full[k], resumed[k]) for k in
                ('head', 'best_head', 'optimizer', 'scheduler', 'rng', 'best_score', 'best_epoch', 'bad_epochs'))
            w5.require(equal, 'Smoke resume does not reproduce uninterrupted state')
            unchanged = r.state_equal(initial, w6.cpu_state(backbone)) and not any(
                p.requires_grad or p.grad is not None for p in backbone.parameters())
            w5.require(unchanged and not backbone.training, 'Frozen backbone changed')
            head = r.new_head(c, 'cuda')
            head.load_state_dict(full['best_head'], strict=True)
            expected = r.evaluate_head(head, x, selected, cmap, c, 'cuda', tick)
            r.atomic_torch(SMOKE / 'head.pt', head.state_dict())
            restored = r.new_head(c, 'cuda')
            restored.load_state_dict(torch.load(SMOKE / 'head.pt', weights_only=True, map_location='cpu'), strict=True)
            actual = r.evaluate_head(restored, x, selected, cmap, c, 'cuda', tick)
            w5.require(actual == expected, 'Smoke strict load differs')
            report.update(status='PASS', resume_exact=True, backbone_unchanged=True,
                          strict_roundtrip=True, feature_shape=list(x.shape))
    except BaseException as exc:
        report.update(status='FAIL', error=repr(exc))
        raise
    finally:
        report['usage_sha256'] = w5.sha(BASE / 'usage.json') if (BASE / 'usage.json').exists() else None
        r.json_out(SMOKE / 'receipt.json', report)
    emit(report)


def plot_and_compare(folder, history, val, cmap, best_epoch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    epochs = [h['epoch'] for h in history]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, [h['train_eval_loss'] for h in history], 'o-', label='Train CE (eval, no augmentation)')
    ax.plot(epochs, [h['val_loss'] for h in history], 'o-', label='Validation CE (eval)')
    ax.axvline(best_epoch, color='gray', linestyle='--', label='Best validation macro-F1 epoch')
    ax.set(xlabel='Epoch', ylabel='Image-balanced crop cross entropy', title='R7: same-mode cross entropy (raw values)')
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(folder / 'cross_entropy.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, [h['train_eval_macro_f1'] for h in history], 'o-', label='Train macro-F1 (eval)')
    ax.plot(epochs, [h['val_macro_f1'] for h in history], 'o-', label='Validation macro-F1')
    ax.axvline(best_epoch, color='gray', linestyle='--'); ax.legend(); ax.grid(alpha=.3)
    ax.set(xlabel='Epoch', ylabel='Macro-F1', ylim=(0, 1), title='R7 train and validation')
    fig.tight_layout(); fig.savefig(folder / 'macro_f1.png', dpi=160); plt.close(fig)
    with (folder / 'train_log.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
    matrix = val['metrics']['confusion_matrix']
    names = [cmap[str(i)] for i in range(len(cmap))]
    with (folder / 'confusion_matrix.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f); writer.writerow(['true / predicted'] + names)
        writer.writerows([[name] + row for name, row in zip(names, matrix)])
    fig, ax = plt.subplots(figsize=(10, 9)); ax.imshow(matrix, cmap='Blues')
    ax.set(xticks=range(8), yticks=range(8), xticklabels=names, yticklabels=names,
           xlabel='Predicted', ylabel='True', title='R7 validation confusion matrix')
    plt.setp(ax.get_xticklabels(), rotation=60, ha='right')
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha='center', va='center')
    fig.tight_layout(); fig.savefig(folder / 'confusion_matrix.png', dpi=160); plt.close(fig)
    w5.require(w5.sha(R6_VAL) == R6_VAL_SHA, 'R6 validation reference changed')
    baseline = w5.read_json(R6_VAL)
    previous = {p['image_id']: p for p in baseline['image_predictions']}
    now = {p['image_id']: p for p in val['image_predictions']}
    w5.require(previous.keys() == now.keys() and all(previous[k]['y_true'] == now[k]['y_true'] for k in now),
               'R6/R7 validation identity mismatch')
    metrics = ('accuracy', 'macro_f1', 'macro_precision', 'macro_recall', 'image_balanced_crop_ce')
    comparison = dict(r6_validation_sha256=R6_VAL_SHA, r6=baseline['metrics'], r7=val['metrics'],
        delta={k: val['metrics'][k] - baseline['metrics'][k] for k in metrics},
        lost_correct=[k for k in now if previous[k]['y_pred'] == previous[k]['y_true'] and now[k]['y_pred'] != now[k]['y_true']],
        gained_correct=[k for k in now if previous[k]['y_pred'] != previous[k]['y_true'] and now[k]['y_pred'] == now[k]['y_true']],
        scope='Recipe comparison, not a single-variable ablation; same expanded train and fixed validation',
        model_selection='PENDING_GROUP_REVIEW', official_test_opened=False)
    r.json_out(folder / 'comparison_R6.json', comparison)


def train(args):
    receipt = w5.read_json(SMOKE / 'receipt.json')
    c, rows, cmap, binding = context(receipt['binding']['source_index']['commit'])
    check_smoke(receipt, binding)
    w6.verify_pixels([v for split in rows.values() for v in split])
    if args.resume:
        w5.require(RUN.exists() and w5.read_json(RUN / 'status.json')['status'] == 'FAILED',
                   'Resume only measured interruption of this same attempt')
        w5.require(w5.read_json(RUN / 'binding.json') == binding, 'Resume binding changed')
    else:
        w5.require(not RUN.exists(), 'Run already exists; never start a second R7 attempt')
    RUN.mkdir(parents=True, exist_ok=True)
    for name, value in [('config.json', c), ('binding.json', binding), ('protocol.json', w5.read_json(PROTOCOL)),
                        ('class_map.json', cmap), ('preprocessing.json', c['preprocessing']), ('smoke.json', receipt)]:
        r.json_out(RUN / name, value)
    for relative in r.SOURCE_FILES:
        target = RUN / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    status = dict(status='RUNNING', training_complete=False, training_pid=os.getpid(), test_opened=False)
    r.json_out(RUN / 'status.json', status)
    try:
        with r.gpu_session('train', args.booking, BASE, resume=args.resume) as (tick, hours):
            backbone, saved_map, base_config = r.backbone_from_r0(R0, REPO, 'cuda')
            w5.require(saved_map == cmap, 'R0 class map differs')
            initial = w6.cpu_state(backbone)
            features = {s: r.cached_features(backbone, c, v, binding, BASE / 'cache' / s, 'cuda', tick)
                        for s, v in rows.items()}
            head = r.new_head(c, 'cuda')
            state = r.fit_head(head, c, features, rows, cmap, RUN, binding, 'cuda', tick, hours, args.resume)
            w5.require(r.state_equal(initial, w6.cpu_state(backbone)), 'Frozen backbone changed')
            val = r.evaluate_head(head, features['val'], rows['val'], cmap, c, 'cuda', tick)
            train_result = r.evaluate_head(head, features['train'], rows['train'], cmap, c, 'cuda', tick)
            payload = dict(format=r.FORMAT, config=c, binding=binding, backbone_config=base_config,
                backbone=initial, head=w6.cpu_state(head), class_map=cmap, best_epoch=state['best_epoch'], validation=val)
            r.atomic_torch(RUN / 'best_model.pt', payload)
            r.json_out(RUN / 'validation.json', val)
            r.json_out(RUN / 'train_predictions.json', train_result)
            r.json_out(RUN / 'metrics.json', dict(best_epoch=state['best_epoch'], epochs_completed=state['epoch'],
                train=train_result['metrics'], val=val['metrics'], test_opened=False))
            status.update(status='TRAINED_AWAITING_RELOAD', training_complete=True,
                          checkpoint_sha256=w5.sha(RUN / 'best_model.pt'))
    except BaseException as exc:
        status.update(status='FAILED', training_complete=False, error=repr(exc))
        raise
    finally:
        r.json_out(RUN / 'status.json', status)
        if (BASE / 'usage.json').exists():
            shutil.copyfile(BASE / 'usage.json', RUN / 'usage.json')
    # CPU-only plots can be regenerated by the package command without retraining.
    plot_and_compare(RUN, state['history'], val, cmap, state['best_epoch'])
    emit(status)
    print('Next: invoke reload in a NEW Python process. Run: ' + str(RUN))


def reload_model(args):
    status = w5.read_json(RUN / 'status.json')
    w5.require(status['training_complete'] and status['status'] == 'TRAINED_AWAITING_RELOAD', 'Need finished training')
    w5.require(os.getpid() != status['training_pid'], 'Reload must use a fresh process')
    target = fresh(RUN / 'reload01.json')
    saved_binding = w5.read_json(RUN / 'binding.json')
    c, rows, cmap, binding = context(saved_binding['source_index']['commit'])
    w5.require(binding == saved_binding, 'Reload binding changed')
    w6.verify_pixels(rows['val'])
    report = dict(status='RUNNING', fresh_process=True, evaluation_split='val', test_opened=False,
                  checkpoint_sha256=status['checkpoint_sha256'], binding=binding, command=sys.argv)
    try:
        with r.gpu_session('reload', args.booking, BASE) as (tick, _):
            backbone, head, payload = r.load_package(RUN / 'best_model.pt', status['checkpoint_sha256'], REPO, 'cuda')
            w5.require(payload['binding'] == binding and payload['class_map'] == cmap, 'Checkpoint binding changed')
            x = r.extract_features(backbone, c, rows['val'], 'cuda', tick)
            actual = r.evaluate_head(head, x, rows['val'], cmap, c, 'cuda', tick)
            expected = w5.read_json(RUN / 'validation.json')
            w5.require(payload['validation'] == expected, 'Exported validation changed')
            comparison = w5.compare_predictions(expected, actual)
            r.json_out(RUN / 'reload01.predictions.json', actual)
            report.update(comparison, predictions_sha256=w5.sha(RUN / 'reload01.predictions.json'),
                validation_images=actual['metrics']['images'], validation_crops=actual['metrics']['crops'])
            w5.require(comparison['passed'], 'Fresh-process exact reload failed')
            report['status'] = 'PASS'
    except BaseException as exc:
        report.update(status='FAIL', error=repr(exc))
        raise
    finally:
        r.json_out(target, report)
        if (BASE / 'usage.json').exists():
            shutil.copyfile(BASE / 'usage.json', RUN / 'usage.json')
    status['status'] = 'COMPLETED_PENDING_INDEPENDENT_REVIEW'
    r.json_out(RUN / 'status.json', status)
    emit(report)


def package(args):
    archive = fresh(BASE / 'handoff' / (r.CONFIG['experiment_id'] + '.zip'))
    status, reload = w5.read_json(RUN / 'status.json'), w5.read_json(RUN / 'reload01.json')
    w5.require(status['status'] == 'COMPLETED_PENDING_INDEPENDENT_REVIEW' and reload['status'] == 'PASS'
               and reload['passed'] and reload['exact_predictions_and_metrics'], 'Training/reload incomplete')
    w5.require(w5.sha(RUN / 'best_model.pt') == status['checkpoint_sha256'] == reload['checkpoint_sha256'], 'Checkpoint changed')
    w5.require(w5.sha(RUN / 'reload01.predictions.json') == reload['predictions_sha256'], 'Reload predictions changed')
    w5.require(w5.read_json(RUN / 'validation.json') == w5.read_json(RUN / 'reload01.predictions.json'), 'Validation changed')
    binding = w5.read_json(RUN / 'binding.json')
    w5.require(binding == reload['binding'], 'Handoff binding changed')
    for relative, sha in binding['source_index']['files_sha256'].items():
        w5.require(w5.sha(RUN / 'source' / relative) == sha, 'Source snapshot changed: ' + relative)
    usage = w5.read_json(BASE / 'usage.json')
    total = r.usage_total(usage)
    w5.require(sum(s['kind'] == 'train' and not s['resumed'] for s in usage['sessions']) == 1, 'Expected exactly one training attempt')
    history, val = w5.read_json(RUN / 'train_log.json'), w5.read_json(RUN / 'validation.json')
    best_epoch = w5.read_json(RUN / 'metrics.json')['best_epoch']
    plot_and_compare(RUN, history, val, w5.read_json(RUN / 'class_map.json'), best_epoch)
    shutil.copyfile(BASE / 'usage.json', RUN / 'usage.json')
    # Keep last_head.pt locally for incident accounting; package best checkpoint only.
    files = [p for p in RUN.rglob('*') if p.is_file() and p.name not in ('last_head.pt', 'handoff.json') and not p.name.endswith('.tmp')]
    manifest = {p.relative_to(RUN).as_posix(): dict(sha256=w5.sha(p), bytes=p.stat().st_size) for p in sorted(files)}
    handoff = dict(experiment_id=r.CONFIG['experiment_id'], checkpoint_format=r.FORMAT,
        checkpoint_sha256=status['checkpoint_sha256'], source=binding['source_index'],
        config_sha256=binding['config_sha256'], metrics=val['metrics'], best_epoch=best_epoch,
        gpu_hours=total / 3600, w6_attempts_added=0, post_w6_training_attempts=1,
        test_opened=False, tv2_independent_review='PENDING', tv4_adapter='PENDING',
        loader='src.training.post_w6_r7.load_package', predictor='src.training.post_w6_r7.predict_crops', files=manifest)
    r.json_out(RUN / 'handoff.json', handoff)
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in files + [RUN / 'handoff.json']:
            z.write(p, p.relative_to(RUN).as_posix())
    with zipfile.ZipFile(archive) as z:
        w5.require(z.testzip() is None, 'ZIP CRC failure')
        for name, entry in manifest.items():
            w5.require(hashlib.sha256(z.read(name)).hexdigest() == entry['sha256'], 'ZIP checksum failure: ' + name)
    sha = w5.sha(archive)
    archive.with_suffix('.zip.sha256').write_text(sha + '  ' + archive.name + '\n', encoding='utf-8')
    evidence = ROOT / 'reports/tv3/post_w6_r7'
    evidence.mkdir(parents=True, exist_ok=True)
    for name in ('handoff.json', 'metrics.json', 'train_log.json', 'train_log.csv', 'cross_entropy.png',
                 'macro_f1.png', 'confusion_matrix.csv', 'confusion_matrix.png', 'comparison_R6.json',
                 'reload01.json', 'usage.json', 'binding.json', 'smoke.json'):
        shutil.copyfile(RUN / name, evidence / name)
    result = dict(status='PACKAGED_PENDING_INDEPENDENT_REVIEW', zip_path=str(archive), zip_sha256=sha,
                  checkpoint_sha256=status['checkpoint_sha256'], report_path=str(evidence), test_opened=False)
    r.json_out(evidence / 'package.json', result)
    emit(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action', required=True)
    p = subs.add_parser('preflight'); p.add_argument('--output', default=str(BASE / 'preflight01.json'))
    for name in ('smoke', 'train', 'reload'):
        p = subs.add_parser(name); p.add_argument('--booking', required=True)
        if name == 'train':
            p.add_argument('--resume', action='store_true', help='Same measured interrupted attempt only')
    subs.add_parser('package')
    args = parser.parse_args()
    dict(preflight=preflight, smoke=smoke, train=train, reload=reload_model, package=package)[args.action](args)


if __name__ == '__main__':
    main()
