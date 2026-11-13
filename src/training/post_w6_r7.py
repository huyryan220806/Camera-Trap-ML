"""Post-W6 R7 linear probe. Historical W5/W6 sources and ledgers are read-only."""
from contextlib import contextmanager
import copy
import math
import os
from pathlib import Path
import random
import time
import uuid

import torch
from torch import nn

from . import dino_probe as w5
from . import dino_w6 as w6
from . import dino_w6_control as control
from .curve_audit import preserved_eval

ROOT = w5.ROOT
FORMAT = 'TV3_POST_W6_R7_V1'
CONFIG = dict(
    experiment_id='POSTW6_R7_LP_seed43_attempt01', seed=43,
    dataset='train_expansion_w6_v1', dataset_sha256=w6.EXPANSION_SHA,
    init_checkpoint_sha256=w6.R0_SHA, vendor_commit=w6.VENDOR,
    init_mode='R0_frozen_backbone_NEW_linear_head', pooling='x_norm_clstoken',
    feature_dim=384, num_classes=8, dropout=0.0, trainable=['head'],
    optimizer=dict(name='SGD', lr=.01, momentum=.9, weight_decay=.0001,
                   dampening=0, nesterov=False, foreach=False),
    scheduler=dict(name='CosineAnnealingLR', T_max=20, eta_min=0),
    epochs=20, patience=5, parent_batch=32, extraction_batch=8, shard_size=128,
    eval_head_batch=128, augmentation=dict(horizontal_flip=0, vertical_flip=0, random_crop=False),
    preprocessing=w6.PREPROCESS, selection='image_macro_f1', checkpoint_tie='earliest_epoch',
    loss='mean_parent_mean_crop_ce', drop_last=False,
    budget=dict(total_gpu_hours=3, official_attempts=1, smoke_max_seconds=600),
    runtime=dict(device='cuda', precision='FP32', amp=False, tf32=False, deterministic=True,
                 num_threads=10, num_interop_threads=10,
                 expected_sha256='7ae3631e33e38e13e848d1be46c8e131bbaca25bc3191ba2a0a300e4a701527a'))
SOURCE_FILES = ('src/__init__.py', 'src/training/__init__.py', 'src/evaluation/__init__.py',
    'src/training/dino_probe.py', 'src/training/dino_w6.py', 'src/training/dino_w6_control.py',
    'src/training/curve_audit.py', 'src/training/post_w6_r7.py', 'scripts/post_w6_r7.py',
    'configs/post_w6/R7.json', 'configs/post_w6/R7.protocol.json')


def validate(c):
    w5.require(c == CONFIG, 'R7 differs from the registered recipe; revise protocol explicitly')


def sources(root=ROOT, commit=None):
    commit = commit or w5.git_revision(root)
    result = dict(commit=commit, files_sha256={})
    for relative in SOURCE_FILES:
        control.committed_file(root / relative, commit, root)
        result['files_sha256'][relative] = w5.sha(root / relative)
    return result


def atomic_torch(path, value):
    for attempt in range(6):
        try:
            w5.atomic_torch(path, value)
            return
        except PermissionError as exc:
            if getattr(exc, 'winerror', None) != 5 or attempt == 5:
                raise
            time.sleep(.05 * 2 ** attempt)


def json_out(path, value):
    control.write_usage(path, value)


def usage_total(usage):
    ids = [s['id'] for s in usage['sessions']]
    w5.require(len(ids) == len(set(ids)), 'Duplicate R7 GPU session')
    values = [s['seconds'] for s in usage['sessions']]
    w5.require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values),
               'Unmeasured interrupted R7 session: preserve ledger and request reviewed accounting')
    total = sum(values)
    w5.require(total <= 10800, 'Post-W6 R7 budget exceeded; preserve actual usage')
    return total


@contextmanager
def gpu_session(kind, booking, folder, resume=False, root=ROOT):
    w5.require(kind in ('smoke', 'train', 'reload') and booking.strip(), 'Need kind and actual GPU booking')
    folder.mkdir(parents=True, exist_ok=True)
    # Use the shared OS lock to prevent simultaneous W6, audit or R7 writers.
    with w5.writer_lock(root / 'outputs/tv3_w6/gpu_lock'):
        path = folder / 'usage.json'
        usage = w5.read_json(path) if path.exists() else dict(version=1, experiment_id=CONFIG['experiment_id'], sessions=[])
        w5.require(usage['experiment_id'] == CONFIG['experiment_id'], 'Wrong post-W6 ledger')
        total = usage_total(usage)
        prior = [s for s in usage['sessions'] if s['kind'] == kind]
        if kind == 'train':
            w5.require(bool(prior) == resume, 'One R7 training attempt only; resume the SAME attempt if interrupted')
            w5.require(not any(s['status'] == 'COMPLETED' for s in prior), 'Training already completed')
        elif kind == 'smoke':
            w5.require(not prior, 'Smoke already attempted; preserve evidence and review before retry')
        else:
            w5.require(any(s['kind'] == 'train' for s in usage['sessions']), 'Train first')
        allowance = min(600 if kind == 'smoke' else 10800, 10800 - total)
        w5.require(allowance > 60, 'Insufficient R7 budget')
        session = dict(id=uuid.uuid4().hex, kind=kind, booking=booking, pid=os.getpid(), resumed=resume,
            attempt_id=CONFIG['experiment_id'] if kind != 'smoke' else 'R7_smoke01',
            started_utc=control.utcnow(), status='RUNNING', seconds=None, heartbeat_seconds=0)
        usage['sessions'].append(session)
        started = time.perf_counter()
        last_write = [-5.]
        json_out(path, usage)
        def tick():
            elapsed = time.perf_counter() - started
            if elapsed - last_write[0] >= 5:
                session['heartbeat_seconds'] = elapsed
                json_out(path, usage)
                last_write[0] = elapsed
            if elapsed >= allowance - 60:
                raise control.BudgetExceeded('R7 budget reached: keep last checkpoint and measured usage')
        def hours():
            return (total + time.perf_counter() - started) / 3600
        try:
            yield tick, hours
            session['status'] = 'COMPLETED'
        except BaseException as exc:
            session.update(status='FAILED', error=repr(exc))
            raise
        finally:
            def refresh():
                session['seconds'] = time.perf_counter() - started
                session['ended_utc'] = control.utcnow()
                if session['seconds'] > allowance:
                    session['status'] = 'BUDGET_EXCEEDED'
            control.write_usage(path, usage, refresh=refresh)
            if session['seconds'] > allowance:
                raise control.BudgetExceeded('Actual R7 overrun recorded; stop and report')


def new_head(c, device):
    # R0 head and R6 weights are never used to initialize this classifier.
    w5.seed_all(c['seed'])
    return nn.Linear(c['feature_dim'], c['num_classes']).to(device)


def backbone_from_r0(path, repo, device):
    w5.require(w5.sha(path) == w6.R0_SHA, 'Wrong initialization checkpoint')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    w5.require(payload['format'] == 'TV3_DINO_LINEAR_V1', 'Wrong R0 format')
    base = copy.deepcopy(payload['config'])
    base['model']['repo_dir'] = str(Path(repo).resolve())
    backbone = w5.load_backbone(base, device, state_dict=payload['backbone'])
    w5.require(not any(p.requires_grad for p in backbone.parameters()), 'Backbone must be frozen')
    return backbone, payload['class_map'], base


def extract_features(backbone, c, rows, device, tick=lambda: None, root=ROOT):
    backbone.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(rows), c['extraction_batch']):
            tick()
            indices = list(range(start, min(start + c['extraction_batch'], len(rows))))
            x = w6.crop_batch(rows, indices, c, root, False).to(device)
            features = backbone.forward_features(x)['x_norm_clstoken']
            w5.require(features.shape == (len(indices), 384) and torch.isfinite(features).all().item(), 'Invalid CLS features')
            parts.append(features.cpu())
    return torch.cat(parts).clone()  # Normal tensors, usable by head autograd.


def cached_features(backbone, c, rows, binding, folder, device, tick=lambda: None, root=ROOT):
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(binding=binding, ordered_rows_sha256=w6.digest(rows), pooling=c['pooling'])
    index_path = folder / 'index.json'
    index = w5.read_json(index_path) if index_path.exists() else dict(identity=identity, shards={})
    w5.require(index['identity'] == identity, 'Feature cache identity mismatch')
    parts = []
    for start in range(0, len(rows), c['shard_size']):
        tick()
        subset = rows[start:start + c['shard_size']]
        path = folder / f'{start:06d}.pt'
        if path.name in index['shards']:
            w5.require(path.exists() and w5.sha(path) == index['shards'][path.name], 'Corrupt feature shard')
            part = torch.load(path, map_location='cpu', weights_only=True)
        else:
            w5.require(not path.exists(), 'Unindexed shard: preserve and review interrupted write')
            part = dict(crop_ids=[r['crop_id'] for r in subset],
                        features=extract_features(backbone, c, subset, device, tick, root))
            atomic_torch(path, part)
            index['shards'][path.name] = w5.sha(path)
            json_out(index_path, index)
        print(f"Features {folder.name}: {min(start + len(subset), len(rows))}/{len(rows)}", flush=True)
        w5.require(part['crop_ids'] == [r['crop_id'] for r in subset] and
            part['features'].shape == (len(subset), 384) and torch.isfinite(part['features']).all().item(), 'Invalid cached features')
        parts.append(part['features'])
    return torch.cat(parts)


def evaluate_head(head, features, rows, cmap, c, device, tick=lambda: None):
    with preserved_eval(head), torch.inference_mode():
        parts = []
        for start in range(0, len(rows), c['eval_head_batch']):
            tick()
            parts.append(head(features[start:start + c['eval_head_batch']].to(device)).cpu())
        return w5.evaluate_logits(torch.cat(parts), rows, cmap)


def fit_head(head, c, features, rows, cmap, folder, binding, device, tick=lambda: None,
             hours=lambda: 0., resume=False, stop_after=None):
    folder.mkdir(parents=True, exist_ok=True)
    from sklearn import metrics as _metrics  # Finish lazy imports before seed/restore.
    optimizer = torch.optim.SGD(head.parameters(), **{k: v for k, v in c['optimizer'].items() if k != 'name'})
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=c['epochs'], eta_min=0)
    state = dict(epoch=0, best_epoch=0, best_score=-1., bad_epochs=0, best_head=None, history=[])
    path = folder / 'last_head.pt'
    if resume and path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        w5.require(state['binding'] == binding, 'Resume config/source/runtime/data/cache changed')
        head.load_state_dict(state['head'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        w5.restore_rng(state['rng'])
    else:
        w5.seed_all(c['seed'])
    groups = w5.groups_for(rows['train'])
    targets = torch.tensor([r['class_id'] for r in rows['train']], device=device)
    for epoch in range(state['epoch'], c['epochs']):
        if state['bad_epochs'] >= c['patience'] or stop_after is not None and epoch >= stop_after:
            break
        started = time.perf_counter()
        head.train()
        order = list(range(len(groups)))
        random.shuffle(order)
        total = 0.
        lr = optimizer.param_groups[0]['lr']
        for start in range(0, len(order), c['parent_batch']):
            tick()
            chosen = [groups[i] for i in order[start:start + c['parent_batch']]]
            indices = [i for group in chosen for i in group]
            local, cursor = [], 0
            for group in chosen:
                local.append(list(range(cursor, cursor + len(group))))
                cursor += len(group)
            optimizer.zero_grad(set_to_none=True)
            logits = head(features['train'][indices].to(device))
            loss = w5.image_balanced_loss(logits, targets[indices], local)
            w5.require(torch.isfinite(loss).item(), 'Nonfinite head loss')
            loss.backward()
            w5.require(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in head.parameters()), 'Invalid gradient')
            optimizer.step()
            total += float(loss.detach()) * len(chosen)
        train_eval = evaluate_head(head, features['train'], rows['train'], cmap, c, device, tick)['metrics']
        val_eval = evaluate_head(head, features['val'], rows['val'], cmap, c, device, tick)['metrics']
        score = val_eval['macro_f1']
        if score > state['best_score']:
            state.update(best_score=score, best_epoch=epoch + 1, bad_epochs=0,
                         best_head={k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
        else:
            state['bad_epochs'] += 1
        scheduler.step()
        reason = ('early_stopping' if state['bad_epochs'] >= c['patience'] else
                  'max_epochs' if epoch + 1 == c['epochs'] else 'running')
        state['history'].append(dict(run_id=c['experiment_id'], epoch=epoch + 1, seed=c['seed'],
            train_loss_online=total / len(groups), train_eval_loss=train_eval['image_balanced_crop_ce'],
            train_eval_accuracy=train_eval['accuracy'], train_eval_macro_f1=train_eval['macro_f1'],
            val_loss=val_eval['image_balanced_crop_ce'], val_accuracy=val_eval['accuracy'], val_macro_f1=score,
            lr_backbone=0., lr_head=lr, train_images=len(groups), val_images=val_eval['images'],
            epoch_seconds=time.perf_counter() - started, gpu_hours_total=hours(), best_epoch=state['best_epoch'],
            stop_reason=reason))
        state.update(epoch=epoch + 1, binding=binding, head=w6.cpu_state(head),
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=w5.rng_state())
        atomic_torch(path, state)
        json_out(folder / 'train_log.json', state['history'])
        json_out(folder / 'PROGRESS.json', dict(run_id=c['experiment_id'], epoch=epoch + 1,
            status=reason, gpu_hours_total=hours(), resume_checkpoint=str(path)))
        print(f"R7 epoch={epoch+1} train_eval_CE={train_eval['image_balanced_crop_ce']:.6f} "
              f"val_CE={val_eval['image_balanced_crop_ce']:.6f} macro_f1={score:.8f}", flush=True)
    w5.require(state['best_head'] is not None, 'No completed epoch')
    head.load_state_dict(state['best_head'], strict=True)
    return state


def state_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(state_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(state_equal(x, y) for x, y in zip(a, b))
    return a == b


def load_package(checkpoint, expected_sha256, repo, device='cpu'):
    w5.require(w5.sha(checkpoint) == expected_sha256, 'R7 checkpoint SHA mismatch')
    p = torch.load(checkpoint, map_location='cpu', weights_only=True)
    w5.require(p['format'] == FORMAT, 'Expected distinct post-W6 R7 package format')
    validate(p['config'])
    w5.require(w6.digest(p['config']) == p['binding']['config_sha256'], 'Package config mismatch')
    base = copy.deepcopy(p['backbone_config'])
    base['model']['repo_dir'] = str(Path(repo).resolve())
    backbone = w5.load_backbone(base, device, state_dict=p['backbone'])
    head = new_head(p['config'], device)
    head.load_state_dict(p['head'], strict=True)
    head.eval()
    return backbone, head, p


def predict_crops(backbone, head, transform, crops, device):
    backbone.eval()
    head.eval()
    with torch.inference_mode():
        features = backbone.forward_features(torch.stack([transform(im.convert('RGB')) for im in crops]).to(device))['x_norm_clstoken']
        return head(features).cpu()
