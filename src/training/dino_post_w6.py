"""TV1 post-W6 experiments. Reuse frozen math, preserve the W5/W6 contracts.

Only train/validation are read. Epoch checkpoints are transactions: interrupted
epochs replay from their saved RNG. No training is started by importing this file.
"""
from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import uuid

import torch
from . import dino_probe as old
from . import dino_w6_r6 as base

ROOT = old.ROOT
FORMAT = 'CAMERATRAP_POST_W6_V1'
SOURCE_FILES = ('src/training/dino_post_w6.py', 'scripts/dino_post_w6.py',
                'src/training/dino_probe.py', 'src/training/dino_w6_r6.py',
                'configs/w6/tv3/R6.3h.frozen.json')
BASE_SHA = '6d32d3b5525053e8ab43eadc190f70da649f0ce7d9ff48889bbb210694f682c4'


def retry_io(fn):
    for i in range(6):
        try:
            return fn()
        except PermissionError as exc:
            if getattr(exc, 'winerror', None) != 5 or i == 5:
                raise
            time.sleep(.05 * 2**i)


def write_json(path, value):
    retry_io(lambda: old.atomic_json(path, value))


def write_checkpoint(path, value):
    retry_io(lambda: old.atomic_torch(path, value))


def load_config(path):
    spec = old.read_json(path)
    old.require(set(spec) == {'schema', 'owner', 'run_id', 'seed', 'weight_decay',
                             'trainable_blocks', 'crop_microbatch', 'max_gpu_hours'}, 'Unknown/missing config fields')
    old.require(spec['schema'] == FORMAT and spec['owner'] == 'TV1', 'Post-W6 owner/schema')
    old.require(spec['run_id'] == 'R7' and spec['seed'] == 43 and
                spec['weight_decay'] == .03 and spec['trainable_blocks'] == 2, 'Only registered R7 recipe supported')
    old.require(type(spec['crop_microbatch']) is int and 1 <= spec['crop_microbatch'] <= 8, 'Microbatch must be 1..8')
    old.require(type(spec['max_gpu_hours']) in (float, int) and 0 < spec['max_gpu_hours'] <= 3, 'Run cap <=3h')
    path = ROOT / 'configs/w6/tv3/R6.3h.frozen.json'
    old.require(old.sha(path) == BASE_SHA, 'R6 reference config changed')
    c = old.read_json(path)
    base.validate_config(c)
    c.update(status='POST_W6', run_id=spec['run_id'], seed=spec['seed'],
             max_gpu_hours=spec['max_gpu_hours'], crop_microbatch=spec['crop_microbatch'])
    c['optimizer']['weight_decay'] = spec['weight_decay']
    c.pop('smoke_evidence', None)
    c['runtime'].update(source_sha=None, runtime_lock=None)
    c['post_w6'] = spec
    return c


def runtime(c, device):
    old.require(device in ('cpu', 'cuda'), 'Explicit CPU/CUDA required')
    if device == 'cuda':
        old.require(torch.cuda.is_available(), 'CUDA unavailable. Use .venv-r7 with CUDA PyTorch; no CPU fallback.')
    torch.set_num_threads(c['runtime']['num_threads'])
    torch.set_num_interop_threads(c['runtime']['num_interop_threads'])
    old.seed_all(c['seed'])
    c['runtime']['device'] = device
    result = old.runtime()
    result['execution_device'] = device
    result['matplotlib'] = version('matplotlib')
    return result


def data(c, pixels=False, train_only=False):
    # The data acceptance is historical evidence, not approval for a new run.
    path = ROOT / 'reports/tv2/TV2_W6_DATA_EXPANSION_APPROVAL_RECEIPT.json'
    receipt = old.read_json(path)
    old.require(receipt['current_lock_status'] == 'OFFICIALLY_APPROVED_BY_TV2' and
                receipt['release_provenance_sha256'] == base.EXPANSION_SHA, 'Data acceptance mismatch')
    registry = {'data_review': {'status':'PASS', 'release_sha256':base.EXPANSION_SHA,
                              'evidence_path':str(path.relative_to(ROOT))}}
    rows, cmap, gate = base.read_data(c, registry, pixels=False, train_only=train_only)
    if pixels:
        unique = list({r['image_id']:r for split in rows.values() for r in split}.values())
        for start in range(0, len(unique), 250):
            base.verify_pixels(unique[start:start+250])
            print(f'Preflight images {min(start+250,len(unique))}/{len(unique)}', flush=True)
    gate['data_acceptance_sha256'] = old.sha(path)
    # Decode count is an operation detail, not a different dataset identity.
    gate.pop('verified_source_images', None)
    return rows, cmap, gate


def source_index():
    return {'git_head': old.git_revision(ROOT),
            'files': {p: old.sha(ROOT / p) for p in SOURCE_FILES}}


def binding(c, gate, cmap, rt, init, vendor):
    old.require(old.sha(init) == base.R0_SHA, 'Wrong R0 checkpoint')
    old.require(old.git_revision(vendor) == base.VENDOR, 'Wrong DINO vendor checkout')
    old.require(not subprocess.check_output(
        ['git', '-C', str(vendor), 'status', '--porcelain', '--untracked-files=normal'], text=True).strip(),
        'DINO vendor checkout must be clean')
    return {'config':c, 'data':gate, 'class_map':cmap, 'runtime':rt,
            'source':source_index(), 'init_sha256':base.R0_SHA, 'vendor_commit':base.VENDOR}


@contextmanager
def preserve_rng_and_modes(model):
    saved = old.rng_state()
    modes = [(module, module.training) for module in model.modules()]
    try:
        yield
    finally:
        old.restore_rng(saved)
        for module, mode in modes:
            module.training = mode


def evaluate(model, c, rows, cmap, tick=lambda: None):
    # Import before RNG capture; sklearn's first import may use global RNG.
    from sklearn import metrics as _metrics
    with preserve_rng_and_modes(model):
        logits = base.validation_logits(model, c, rows, c['runtime']['device'], tick=tick)
        result = old.evaluate_logits(logits, rows, cmap)
    old.require(all(math.isfinite(result['metrics'][k]) for k in
                    ('accuracy', 'macro_f1', 'image_balanced_crop_ce')), 'Non-finite evaluation')
    return result


def compact(result):
    return {k:result['metrics'][k] for k in ('image_balanced_crop_ce', 'accuracy', 'macro_f1', 'images', 'crops')}


def plot_history(history, folder):
    if not history:
        return
    # Plot imports/rendering must not perturb the training RNG stream.
    saved = old.rng_state()
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        epochs = [r['epoch'] for r in history]
        best = max(history, key=lambda r:r['validation']['macro_f1'])['epoch']
        specs = [('loss', 'Cross-entropy', 'image_balanced_crop_ce'),
                 ('accuracy', 'Accuracy (%)', 'accuracy'), ('macro_f1', 'Macro-F1 (%)', 'macro_f1')]
        for name, label, key in specs:
            fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
            scale = 1 if name == 'loss' else 100
            if name == 'loss':
                ax.plot(epochs, [r['train_loss_online'] for r in history], ':', color='#888888', label='Train online')
            for split, color in [('train_eval', '#1b6a48'), ('validation', '#2869a0')]:
                ax.plot(epochs, [scale*r[split][key] for r in history], marker='o', ms=3,
                        color=color, label='Train eval' if split=='train_eval' else 'Validation')
            ax.axvline(best, color='#aa7426', ls='--', lw=1, label=f'Best epoch {best}')
            ax.set(xlabel='Epoch', ylabel=label, title=name.replace('_', ' ')+' / image-level evaluation')
            if name != 'loss':
                ax.set_ylim(0, 100)
            else:
                ax.set_ylim(bottom=0)
            ax.grid(alpha=.2);ax.legend()
            temp = folder/(name+'.tmp.png')
            fig.savefig(temp, dpi=170)
            plt.close(fig)
            retry_io(lambda: os.replace(temp, folder/(name+'.png')))
    finally:
        old.restore_rng(saved)


def write_history(state, folder):
    write_json(folder/'train_log.json', state['history'])
    csv_rows = []
    for r in state['history']:
        row = {'epoch':r['epoch'], 'train_loss_online':r['train_loss_online'],
               'lr_backbone':r['learning_rates'][0], 'lr_head':r['learning_rates'][-1],
               'seconds':r['seconds']}
        for split in ('train_eval', 'validation'):
            row.update({split+'_'+k:v for k,v in r[split].items()})
        csv_rows.append(row)
    if csv_rows:
        temp = folder/'metrics.csv.tmp'
        with temp.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
        retry_io(lambda: os.replace(temp, folder/'metrics.csv'))
    plot_history(state['history'], folder/'plots')


def write_best(state, folder, c, cmap, bound):
    if state['best_state'] is not None:
        write_checkpoint(folder/'best_model.pt', dict(format=FORMAT, config=c, binding=bound,
            model=state['best_state'], epoch=state['best_epoch'], class_map=cmap))
        (folder/'best_model.sha256').write_text(old.sha(folder/'best_model.pt')+'\n', encoding='ascii')
        # Keep an evaluable candidate even when the next epoch hits the time cap.
        write_json(folder/'validation.json', state['best_validation'])


def train_epochs(model, c, rows, cmap, folder, bound, resume=False,
                 tick=lambda: None, epoch_callback=lambda state: None):
    from sklearn import metrics as _metrics
    folder = Path(folder)
    optimizer = base.optimizer_for(model, c)
    scheduler = base.scheduler_for(optimizer, c)
    path = folder/'last_model.pt'
    if resume:
        state = torch.load(path, map_location='cpu', weights_only=True)
        old.require(state['format'] == FORMAT+'_RESUME' and state['binding'] == bound, 'Resume binding changed')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        old.restore_rng(state['rng'])
        # Heal derivative files if a prior process died after committing last_model.pt.
        write_best(state, folder, c, cmap, bound)
        write_history(state, folder)
    else:
        old.require(not path.exists(), 'Run exists; use --resume')
        old.seed_all(c['seed'])
        state = dict(epoch=0, history=[], best_score=-1., best_epoch=0, best_state=None,
                     best_validation=None, bad_epochs=0)
        state.update(format=FORMAT+'_RESUME', binding=bound, model=base.cpu_state(model),
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=old.rng_state())
        write_checkpoint(path, state)
    groups = old.groups_for(rows['train'])
    for epoch in range(state['epoch'], c['epochs']):
        if state['bad_epochs'] >= c['patience']:
            break
        if (folder/'STOP.request').exists():
            raise InterruptedError('STOP.request: paused at epoch boundary. Remove this marker before resume.')
        tick(); started = time.perf_counter();model.train()
        print(f"{c['run_id']} epoch={epoch+1}/{c['epochs']} training {len(groups)} images", flush=True)
        order = list(range(len(groups)));random.shuffle(order)
        total = 0.;rates = [g['lr'] for g in optimizer.param_groups]
        for start in range(0, len(order), c['parent_batch']):
            tick()
            chosen = [groups[i] for i in order[start:start+c['parent_batch']]]
            optimizer.zero_grad(set_to_none=True)
            loss = base.backward_parent_batch(model, rows['train'], chosen, c, c['runtime']['device'], tick=tick)
            old.require(math.isfinite(loss), 'Non-finite training loss')
            optimizer.step();total += loss * len(chosen)
            if (start//c['parent_batch']+1) % 50 == 0:
                print(f'  trained {min(start+c["parent_batch"],len(groups))}/{len(groups)} images', flush=True)
        # These two passes use the same completed-epoch weights and preprocessing.
        print('  evaluating full train, then validation (no augmentation)', flush=True)
        train_result = evaluate(model, c, rows['train'], cmap, tick)
        val_result = evaluate(model, c, rows['val'], cmap, tick)
        score = val_result['metrics']['macro_f1']
        if score > state['best_score']:
            state.update(best_score=score, best_epoch=epoch+1, bad_epochs=0,
                         best_state=base.cpu_state(model), best_validation=val_result)
        else:
            state['bad_epochs'] += 1
        scheduler.step()
        if c['runtime']['device']=='cuda':
            torch.cuda.synchronize()
        state['history'].append(dict(epoch=epoch+1, train_loss_online=total/len(groups),
             train_eval=compact(train_result), validation=compact(val_result), learning_rates=rates,
             seconds=time.perf_counter()-started))
        state.update(epoch=epoch+1, model=base.cpu_state(model), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), rng=old.rng_state())
        # Source changes must never get silently incorporated into the next epoch.
        if 'source' in bound:
            old.require(source_index()['files'] == bound['source']['files'], 'Source changed while running')
        write_checkpoint(path, state)
        write_best(state, folder, c, cmap, bound)
        write_history(state, folder)
        progress(folder, 'RUNNING', state)
        print(f"{c['run_id']} epoch={epoch+1} train_eval_acc={train_result['metrics']['accuracy']:.4f} "
              f"val_acc={val_result['metrics']['accuracy']:.4f} val_macro_f1={score:.6f} best={state['best_epoch']}", flush=True)
        epoch_callback(state)
    old.require(state['best_state'] is not None, 'No completed epoch yet')
    model.load_state_dict(state['best_state'], strict=True)
    result = evaluate(model, c, rows['val'], cmap, tick)
    write_json(folder/'validation.json', result)
    progress(folder, 'COMPLETED', state)
    return state, result


def progress(folder, status, state=None, error=None):
    last = state or {}
    text = (f'# {folder.name}\n\nStatus: {status}\nCompleted epoch: {last.get("epoch", "see last_model.pt")}\n'
            f'Best epoch: {last.get("best_epoch", "see last_model.pt")}\n'
            'Resume the SAME run using the original config plus --resume. Partial epochs replay from last_model.pt.\n'
            'Logs: train_log.json, metrics.csv. Charts: plots/loss.png, accuracy.png, macro_f1.png.\n'
            f'Error/stop reason: {error or "none"}\n')
    (folder/'PROGRESS.md').write_text(text, encoding='utf-8')


class BudgetExceeded(RuntimeError):
    pass


@contextmanager
def session(folder, key, kind, cap_hours, command):
    """Caller holds the campaign writer lock. A killed process needs reconciliation."""
    ledger_path = folder/'usage.json'
    ledger = old.read_json(ledger_path) if ledger_path.exists() else {'sessions':[]}
    old.require(not any(s['status']=='RUNNING' for s in ledger['sessions']),
                'Unclosed session: use reconcile with measured seconds before continuing')
    used = sum(s['seconds'] for s in ledger['sessions'])
    run_used = sum(s['seconds'] for s in ledger['sessions'] if s['key']==key)
    old.require(used < 9*3600 and run_used < cap_hours*3600, 'Recorded budget exhausted')
    record = dict(id=uuid.uuid4().hex, key=key, kind=kind, seconds=0., status='RUNNING',
                  started_utc=datetime.now(timezone.utc).isoformat(), command=command)
    ledger['sessions'].append(record);write_json(ledger_path, ledger)
    start = time.perf_counter();last_write = start
    def tick():
        nonlocal last_write
        record['seconds'] = time.perf_counter()-start
        if time.perf_counter()-last_write >= 15:
            write_json(ledger_path, ledger);last_write = time.perf_counter()
        if used+record['seconds'] >= 9*3600 or run_used+record['seconds'] >= cap_hours*3600:
            raise BudgetExceeded('Wall-time GPU-session budget reached; keep checkpoints and ledger')
    try:
        yield tick
        tick()
        record['status'] = 'COMPLETED'
    except BaseException as exc:
        record.update(status='INTERRUPTED' if isinstance(exc,(KeyboardInterrupt,InterruptedError)) else 'STOPPED', error=repr(exc))
        raise
    finally:
        record['seconds'] = time.perf_counter()-start
        record['ended_utc'] = datetime.now(timezone.utc).isoformat();write_json(ledger_path, ledger)


def snapshot(folder, bound):
    write_json(folder/'binding.json', bound)
    write_json(folder/'config.json', bound['config'])
    for relative, expected in bound['source']['files'].items():
        source = ROOT/relative;target = folder/'source'/relative
        old.require(old.sha(source)==expected, 'Source changed before snapshot')
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
