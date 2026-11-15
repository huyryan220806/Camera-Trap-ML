"""Portable evaluation of the immutable TV1 R7 handoff dated 2026-11-15.

No training, optimizer, resume, Test evaluation or historical ledger mutation.
Original math is imported under a private namespace from verified intake source.
"""
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import stat
import sys
import time
import types
import uuid
import zipfile

ZIP_SHA = '9781bfb8c86fd230b74b27acd6a8d2fcad5ea3261c641f43739ad7a1721546ca'
INDEX_SHA = '28b49dd7b27f23fcd3c0b413613a8abeac15cfc0397c440c0212f7ecd9e74113'
BEST_SHA = '8fcb6da373290a0a2da17ca8057bb7ad45792ddedb5ecc66760722d340c5de28'
RUN_REL = Path('outputs/post_w6/runs/R7_attempt01')
METRICS = ('accuracy', 'macro_f1', 'macro_precision', 'macro_recall', 'image_balanced_crop_ce')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def confined(root, relative):
    root = Path(root).resolve()
    p = Path(relative)
    require(not p.is_absolute() and ':' not in str(relative) and '\\' not in str(relative), 'Unsafe relative path')
    path = (root / p).resolve()
    require(path.is_relative_to(root), 'Path escapes root')
    return path


def intake(archive, destination):
    archive, destination = Path(archive).resolve(), Path(destination).resolve()
    require(sha(archive) == ZIP_SHA, 'Wrong TV1 15/11 ZIP; checksum differs from TV2 received package')
    require(not destination.exists(), 'Intake output exists; preserve it')
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        require(len({m.filename for m in members}) == len(members), 'Duplicate archive path')
        for m in members:
            confined(destination, m.filename)
            require(not stat.S_ISLNK(m.external_attr >> 16), 'Symlink in ZIP')
        require(z.testzip() is None, 'ZIP CRC error')
        index = json.loads(z.read('PACKAGE_CONTENTS.json'))
        entries = index['files']
        require(len({e['path'] for e in entries}) == len(entries), 'Duplicate index entry')
        for e in entries:
            content = z.read(e['path'])
            require(len(content) == e['bytes'] and hashlib.sha256(content).hexdigest() == e['sha256'],
                    'Payload checksum error: ' + e['path'])
        require(set(z.namelist()) == {e['path'] for e in entries} | {'PACKAGE_CONTENTS.json', 'BAT_DAU_O_DAY.md'},
                'Unlisted or missing archive payload')
        destination.parent.mkdir(parents=True, exist_ok=True)
        require(shutil.disk_usage(destination.parent).free > sum(m.file_size for m in members) + 512 * 1024**2,
                'Insufficient free disk space')
        destination.mkdir()
        z.extractall(destination)
    receipt = dict(status='INTAKE_CHECKSUM_VERIFIED', zip_sha256=ZIP_SHA, payload_count=len(entries),
        checkpoint_sha256=sha(destination / RUN_REL / 'best_model.pt'),
        publisher_sidecar_verified=False, reference='TV2 supplied received-package SHA; sender sidecar unavailable',
        training_performed=False, test_inference_performed=False)
    require(receipt['checkpoint_sha256'] == BEST_SHA, 'Wrong best checkpoint')
    write(destination / 'TV3_INTAKE_RECEIPT.json', receipt)
    return receipt


def verify_source(root, binding):
    for relative, expected in binding['source']['files'].items():
        require(sha(confined(root, relative)) == expected, 'Original source mismatch: ' + relative)
        require(sha(confined(root / RUN_REL / 'source', relative)) == expected,
                'Source snapshot mismatch: ' + relative)


def verify_intake(root):
    index = root / 'PACKAGE_CONTENTS.json'
    require(sha(index) == INDEX_SHA, 'Intake package index changed')
    # Recheck all payload bytes; holdout metadata is hashed only, never parsed.
    for entry in read(index)['files']:
        path = confined(root, entry['path'])
        require(path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256'],
                'Intake payload changed: ' + entry['path'])


def load_original(root):
    """Call only after verify_source; the namespace never shadows checkout src."""
    name = '_tv1_r7_' + uuid.uuid4().hex
    for suffix, location in [('', root), ('.training', root / 'src/training')]:
        module = types.ModuleType(name + suffix)
        module.__path__ = [str(location)]
        sys.modules[name + suffix] = module
    loaded = []
    for short in ('dino_probe', 'dino_w6_r6', 'dino_post_w6'):
        fullname = name + '.training.' + short
        spec = importlib.util.spec_from_file_location(fullname, root / 'src/training' / (short + '.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[fullname] = module
        spec.loader.exec_module(module)
        loaded.append(module)
    return loaded


def compare(reference, actual):
    """Pair by IDs, reject identity/GT/support mismatches before numeric deltas."""
    import numpy as np
    def keyed(result, field, key):
        rows = result[field]
        table = {p[key]: p for p in rows}
        require(len(table) == len(rows), 'Duplicate prediction ID')
        return table
    rc, ac = [keyed(p, 'crop_predictions', 'crop_id') for p in (reference, actual)]
    ri, ai = [keyed(p, 'image_predictions', 'image_id') for p in (reference, actual)]
    require(rc.keys() == ac.keys() and ri.keys() == ai.keys(), 'Prediction ID coverage mismatch')
    require(all(rc[k]['y_true'] == ac[k]['y_true'] and rc[k]['image_id'] == ac[k]['image_id'] for k in rc)
            and all(ri[k]['y_true'] == ai[k]['y_true'] and ri[k]['crop_count'] == ai[k]['crop_count'] for k in ri),
            'Prediction GT/parent/support mismatch')
    def max_delta(table_a, table_b, field):
        a = np.asarray([table_a[k][field] for k in sorted(table_a)], dtype=np.float64)
        b = np.asarray([table_b[k][field] for k in sorted(table_a)], dtype=np.float64)
        require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), 'Invalid prediction vectors')
        return float(np.max(np.abs(a - b)))
    metric_deltas = {k: actual['metrics'][k] - reference['metrics'][k] for k in METRICS}
    crop_changes = [k for k in sorted(rc) if int(np.argmax(rc[k]['logits'])) != int(np.argmax(ac[k]['logits']))]
    image_changes = [k for k in sorted(ri) if ri[k]['y_pred'] != ai[k]['y_pred']]
    maximum = max_delta(rc, ac, 'logits')
    passed = maximum <= 1e-6 and max(abs(v) for v in metric_deltas.values()) <= 1e-6 and not crop_changes and not image_changes
    return dict(max_abs_logit_delta=maximum, max_crop_probability_delta=max_delta(rc, ac, 'probabilities'),
        max_image_probability_delta=max_delta(ri, ai, 'probabilities'), metric_deltas=metric_deltas,
        image_prediction_changes=len(image_changes), changed_image_ids=image_changes,
        crop_prediction_changes=len(crop_changes), changed_crop_ids=crop_changes,
        meets_original_numeric_thresholds=passed, comparison='paired_by_ID')


@contextmanager
def inference_state(model, old):
    from sklearn import metrics as _metrics
    import torch
    rng, modes = old.rng_state(), [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        with torch.inference_mode():
            yield
    finally:
        old.restore_rng(rng)
        for module, flag in modes:
            module.training = flag


def evaluate(model, c, rows, cmap, device, data_root, base, old, tick):
    with inference_state(model, old):
        logits = base.validation_logits(model, c, rows, device, root=data_root, tick=tick)
        result = old.evaluate_logits(logits, rows, cmap)
    # Include a label on every crop, retaining original unrounded logits/probabilities.
    for p in result['crop_predictions']:
        p['y_pred'] = max(range(len(cmap)), key=lambda i: p['logits'][i])
        p['label_true'] = cmap[str(p['y_true'])]
        p['label_pred'] = cmap[str(p['y_pred'])]
    for p in result['image_predictions']:
        p['label_true'] = cmap[str(p['y_true'])]
        p['label_pred'] = cmap[str(p['y_pred'])]
    return result


def state_sha(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        h.update(tensor.detach().cpu().contiguous().view(-1).view(__import__('torch').uint8).numpy().tobytes())
    return h.hexdigest()


def artifact_index(output):
    return {p.relative_to(output).as_posix(): dict(sha256=sha(p), bytes=p.stat().st_size)
            for p in sorted(output.rglob('*')) if p.is_file() and p.name != 'ARTIFACTS.json'}


def replay(args):
    import torch
    root = Path(args.intake_root).resolve()
    run = root / RUN_REL
    checkpoint, output = Path(args.checkpoint).resolve(), Path(args.output).resolve()
    data_root = Path(args.data_root).resolve()
    manifests = Path(args.manifest_root).resolve() if args.manifest_root else root
    require(args.checkpoint_sha256.lower() == BEST_SHA and sha(checkpoint) == BEST_SHA, 'Wrong R7 epoch11 checkpoint SHA')
    require(not output.exists(), 'Output exists; preserve prior evidence and choose a new output')
    require(not output.is_relative_to(root) and not output.is_relative_to(data_root / 'data/images'),
            'Replay output must be outside intake and image tree')
    require(args.evaluator.strip() and args.booking.strip(), 'Evaluator and actual booking required')
    verify_intake(root)
    binding = read(run / 'binding.json')
    verify_source(root, binding)  # Verify before importing any original code.
    protected = [checkpoint, run / 'binding.json', run / 'config.json', run / 'validation.json',
                 run / 'train_log.json', root / 'outputs/post_w6/usage.json', run / 'last_model.pt']
    protected.extend(confined(root, p) for p in binding['source']['files'])
    protected.extend(confined(run / 'source', p) for p in binding['source']['files'])
    before = {str(p): sha(p) for p in protected}
    old, base, original = load_original(root)
    effective = original.load_config(root / 'configs/post_w6/R7.json')
    require(effective == binding['config'] == read(run / 'config.json'), 'Original config/binding mismatch')
    require(effective['preprocessing'] == base.PREPROCESS and effective['seed'] == 43, 'Frozen preprocessing/seed mismatch')
    source_current = {str(p.relative_to(Path(__file__).resolve().parents[2])): sha(p) for p in
        (Path(__file__).resolve(), Path(__file__).resolve().parents[2] / 'scripts/replay_tv1_r7.py')}
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    require(payload['format'] == original.FORMAT and payload['epoch'] == 11 and
        payload['binding'] == binding and payload['config'] == effective and payload['class_map'] == binding['class_map'],
        'Checkpoint format/epoch/binding/config/class map mismatch')
    for relative, expected in binding['data']['files'].items():
        require(sha(confined(manifests / 'data/processed/comparison_v1', relative)) == expected, 'Comparison manifest changed')
    for relative, expected in binding['data']['expansion']['files'].items():
        require(sha(confined(manifests / 'data/processed/train_expansion_w6_v1', relative)) == expected, 'Expansion manifest changed')
    receipt_path = manifests / 'reports/tv2/TV2_W6_DATA_EXPANSION_APPROVAL_RECEIPT.json'
    require(sha(receipt_path) == binding['data']['data_acceptance_sha256'], 'Data acceptance changed')
    receipt = read(receipt_path)
    require(receipt['current_lock_status'] == 'OFFICIALLY_APPROVED_BY_TV2' and
        receipt['release_provenance_sha256'] == base.EXPANSION_SHA, 'Expansion not accepted')
    registry = {'data_review': dict(status='PASS', release_sha256=base.EXPANSION_SHA,
                                  evidence_path='reports/tv2/TV2_W6_DATA_EXPANSION_APPROVAL_RECEIPT.json')}
    rows, cmap, gate = base.read_data(effective, registry, root=manifests, pixels=False)
    # Match original.data(): decoding count is operational, not dataset identity.
    gate.pop('verified_source_images', None)
    gate['data_acceptance_sha256'] = sha(receipt_path)
    require(gate == binding['data'] and cmap == binding['class_map'] and len(cmap) == 8, 'Data identity changed')
    require({s: (len(old.groups_for(v)), len(v)) for s, v in rows.items()} ==
            {'train': (4246, 4729), 'val': (600, 680)}, 'Wrong train/val support')
    splits = ('train', 'val') if args.split == 'both' else (args.split,)
    output.mkdir(parents=True)
    for relative, expected in source_current.items():
        target = output / 'replay_source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).resolve().parents[2] / relative, target)
        require(sha(target) == expected, 'Replay source copy changed')
    usage = dict(evaluator=args.evaluator, booking=args.booking, kind='evaluation_only', status='RUNNING',
                 started_utc=datetime.now(timezone.utc).isoformat(), seconds=None, heartbeat_seconds=0,
                 training_performed=False, test_inference_performed=False)
    write(output / 'usage.json', usage)
    started, last_heartbeat = time.perf_counter(), [-10.]
    report = dict(status='RUNNING', evaluator=args.evaluator, checkpoint_sha256=BEST_SHA, epoch=11,
        original_binding=binding, actual_paths=dict(checkpoint=str(checkpoint), data_root=str(data_root), manifest_root=str(manifests)),
        replay_source_sha256=source_current, training_performed=False, test_inference_performed=False,
        augmentation=False, original_files_before=before, splits={}, acceptance='PENDING_TV2')
    def tick():
        elapsed = time.perf_counter() - started
        if elapsed - last_heartbeat[0] >= 5:
            usage['heartbeat_seconds'] = elapsed
            write(output / 'usage.json', usage)
            last_heartbeat[0] = elapsed
        require(elapsed < args.max_seconds, 'Replay time limit reached; preserve outputs')
    try:
        for split in splits:
            unique = list({v['image_id']: v for v in rows[split]}.values())
            for start in range(0, len(unique), 250):
                tick()
                base.verify_pixels(unique[start:start + 250], root=data_root)
                print(f'Preflight {split}: {min(start+250,len(unique))}/{len(unique)}', flush=True)
        # Mutate only a deep copy for execution; original binding/payload remain intact.
        execution = copy.deepcopy(effective)
        rt = original.runtime(execution, args.device)
        original_rt = binding['runtime']
        differences = {k: dict(original=original_rt.get(k), actual=rt.get(k)) for k in original_rt.keys() | rt.keys()
                       if original_rt.get(k) != rt.get(k)}
        report.update(current_runtime=rt, runtime_identical=not differences, runtime_differences=differences,
                      current_git_head=old.git_revision(Path(__file__).resolve().parents[2]))
        require(not differences or args.allow_runtime_difference, 'Runtime differs; pass --allow-runtime-difference to measure and disclose')
        model, loaded_map = base.initialize(execution, root / 'outputs/tv4/w5/intake_20261102/DINOv3_LP_run01/best_model.pt',
                                          Path(args.vendor).resolve(), args.device, root=root)
        require(loaded_map == cmap, 'Initialization class map mismatch')
        model.load_state_dict(payload['model'], strict=True)
        model.eval()
        weights_before = state_sha(model)
        history = read(run / 'train_log.json')
        historical = next(h for h in history if h['epoch'] == 11)
        for split in splits:
            print(f'Evaluating {split}: {len(rows[split])} crops', flush=True)
            result = evaluate(model, execution, rows[split], cmap, args.device, data_root, base, old, tick)
            require(all(math.isfinite(result['metrics'][k]) for k in METRICS), 'Nonfinite metric')
            write(output / (split + '.predictions.json'), result)
            write(output / (split + '.metrics.json'), result['metrics'])
            summary = dict(metrics=result['metrics'])
            if split == 'val':
                summary['comparison'] = compare(read(run / 'validation.json'), result)
            else:
                compact = historical['train_eval']
                summary['historical_metric_deltas'] = {k: result['metrics'][k] - compact[k] for k in compact}
                summary['prediction_reference'] = 'UNAVAILABLE: original train has aggregate metrics only'
            report['splits'][split] = summary
            print(split, {k: result['metrics'][k] for k in ('accuracy', 'macro_f1', 'images', 'crops')}, flush=True)
        require(weights_before == state_sha(model), 'Model weights/buffers changed during inference')
        report['model_state_unchanged'] = True
        if args.device == 'cuda':
            torch.cuda.synchronize()
        val_comparison = report['splits'].get('val', {}).get('comparison')
        if differences:
            report['status'] = 'MEASURED_PENDING_RUNTIME_REVIEW'
        elif val_comparison is None:
            report['status'] = 'TRAIN_MEASURED_VALIDATION_PENDING'
        else:
            train_deltas = report['splits'].get('train', {}).get('historical_metric_deltas', {})
            passed = val_comparison['meets_original_numeric_thresholds'] and all(abs(v) <= 1e-6 for v in train_deltas.values())
            report['status'] = 'REPLAY_MATCH' if passed else 'REPLAY_MISMATCH'
        usage['status'] = 'COMPLETED'
    except BaseException as exc:
        usage.update(status='FAILED', error=repr(exc))
        report.update(status='FAILED', error=repr(exc))
        raise
    finally:
        usage.update(seconds=time.perf_counter() - started, ended_utc=datetime.now(timezone.utc).isoformat())
        write(output / 'usage.json', usage)
        after = {str(p): sha(p) for p in protected}
        report.update(original_files_after=after, original_files_unchanged=after == before)
        if after != before:
            report.update(status='FAILED', error='Historical input files changed during replay')
        write(output / 'replay.json', report)
        write(output / 'ARTIFACTS.json', artifact_index(output))
    require(report['original_files_unchanged'], 'Historical files changed')
    require(report['status'] != 'REPLAY_MISMATCH', 'Replay mismatch; evidence saved for TV2')
    return report
