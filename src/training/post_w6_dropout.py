"""Controlled dropout comparison against immutable TV1 R7, never W6/Test.

Training arithmetic, preprocessing and scheduler come from checksum-verified
TV1 source. Eleven is a stopping boundary, not a new cosine horizon. Checkpoints
are state_dict packages: reload MUST reinstall the parameter-free head hook.
"""
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
import uuid
import zipfile

import torch
from . import replay_tv1_r7 as ref
from .r7_head_dropout import add_head_dropout, verify_r0

ROOT = Path(__file__).resolve().parents[2]
FORMAT = 'TV3_HEAD_DROPOUT_V1'
EXPERIMENT = 'R8_DROPOUT01_seed43_attempt01'
SOURCE = ('src/training/post_w6_dropout.py', 'src/training/r7_head_dropout.py', 'src/training/dino_probe.py',
          'src/training/replay_tv1_r7.py', 'scripts/post_w6_dropout.py')
EXPECTED = dict(schema=FORMAT, experiment_id=EXPERIMENT, reference='TV1_R7_2026_11_15',
    reference_checkpoint_sha256=ref.BEST_SHA, head_dropout=.1, completed_epochs=11,
    scheduler_horizon_epochs=20, stopping_policy='fixed_11_completed_epochs_or_budget_or_error',
    campaign_cap_gpu_hours=3.75, training_reserve_for_reload_seconds=900,
    selection='validation_image_macro_f1_then_earliest_epoch', test_allowed=False)
require, sha, read = ref.require, ref.sha, ref.read


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode('utf-8')).hexdigest()


def retry_io(action):
    for attempt in range(6):
        try:
            return action()
        except PermissionError as exc:
            if getattr(exc, 'winerror', None) != 5 or attempt == 5:
                raise
            time.sleep(.05 * 2**attempt)


def atomic(path, value, checkpoint=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temp name; a failed operation retains its file for incident review.
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    if checkpoint:
        def save_checkpoint():
            # Open in Python so Windows sharing violations remain PermissionError,
            # rather than being wrapped as a generic torch serialization error.
            with temp.open('wb') as stream:
                torch.save(value, stream)
                stream.flush()
        retry_io(save_checkpoint)
    else:
        retry_io(lambda: temp.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                                    allow_nan=False) + '\n', encoding='utf-8'))
    retry_io(lambda: os.replace(temp, path))


def fresh(path):
    path = Path(path)
    require(not path.exists(), 'Output exists; preserve it: ' + str(path))
    return path


def source_index():
    return {name: sha(ROOT / name) for name in SOURCE}


def usage_total(ledger):
    sessions = ledger.get('sessions', [])
    require(len({s['id'] for s in sessions}) == len(sessions), 'Duplicate GPU session')
    for s in sessions:
        require(s['status'] in ('COMPLETED', 'FAILED', 'STOPPED') and
                type(s.get('seconds')) in (int, float) and math.isfinite(s['seconds']) and s['seconds'] >= 0,
                'Unmeasured/open session; preserve ledger and reconcile before continuing')
    return sum(s['seconds'] for s in sessions)


@contextmanager
def gpu_session(campaign, kind, booking, spec, *, resume=False):
    """Caller holds an OS writer lock. Count every failed/stopped GPU session."""
    require(booking.strip(), 'Actual GPU/date/time booking required')
    path = campaign / 'usage.json'
    ledger = read(path) if path.exists() else dict(experiment_id=EXPERIMENT, sessions=[])
    require(ledger['experiment_id'] == EXPERIMENT, 'Wrong ledger')
    used = usage_total(ledger)
    previous = [s for s in ledger['sessions'] if s['kind'] == 'train']
    if kind == 'train':
        require(bool(previous) == resume, 'Existing attempt requires --resume; no new attempt')
    reserve = spec['training_reserve_for_reload_seconds'] if kind == 'train' else 0
    limit = spec['campaign_cap_gpu_hours'] * 3600 - reserve
    require(used < limit, 'Campaign GPU budget exhausted')
    record = dict(id=uuid.uuid4().hex, kind=kind, booking=booking, pid=os.getpid(),
                  started_utc=now(), seconds=None, heartbeat_seconds=0., status='RUNNING', resume=resume)
    ledger['sessions'].append(record)
    atomic(path, ledger)
    start, heartbeat = time.perf_counter(), [0.]
    def tick():
        elapsed = time.perf_counter() - start
        if elapsed - heartbeat[0] >= 5:
            record['heartbeat_seconds'] = elapsed
            atomic(path, ledger)
            heartbeat[0] = elapsed
        if used + elapsed >= limit:
            raise TimeoutError('GPU cap/reserve reached; preserve SAME attempt and completed epochs')
    try:
        yield tick
        torch.cuda.synchronize()
        tick()
        record['status'] = 'COMPLETED'
    except BaseException as exc:
        record.update(status='STOPPED' if isinstance(exc, (TimeoutError, KeyboardInterrupt)) else 'FAILED',
                      error=repr(exc))
        raise
    finally:
        record.update(seconds=time.perf_counter()-start, ended_utc=now())
        atomic(path, ledger)


def prepare(args, device='cpu', pixels=False):
    """Read and verify historical files; never write into the reference intake."""
    intake, data = Path(args.intake_root).resolve(), Path(args.data_root).resolve()
    spec = read(args.config)
    require(spec == EXPECTED, 'Candidate changed; new protocol review required')
    ref.verify_intake(intake)
    original_binding = read(intake / ref.RUN_REL / 'binding.json')
    ref.verify_source(intake, original_binding)
    old, base, original = ref.load_original(intake)
    c = original.load_config(intake / 'configs/post_w6/R7.json')
    require(c == original_binding['config'] == read(intake / ref.RUN_REL / 'config.json'), 'R7 config changed')
    require(c['recipe'] == 'R2' and c['seed'] == 43 and c['epochs'] == 20 and
            c['optimizer']['weight_decay'] == .03 and c['crop_microbatch'] == 8, 'Wrong R7 reference')
    if device == 'cpu':
        # CPU preflight must also work in a sandbox with no accessible GPU.
        torch.set_num_threads(c['runtime']['num_threads'])
        torch.set_num_interop_threads(c['runtime']['num_interop_threads'])
        old.seed_all(c['seed'])
        rt = dict(execution_device='cpu', python=sys.version, torch=str(torch.__version__),
                  os=platform.platform(), gpu='NOT_QUERIED', runtime_locked=False)
    else:
        rt = original.runtime(copy.deepcopy(c), device)
    differences = {k: dict(reference=original_binding['runtime'].get(k), actual=rt.get(k))
        for k in rt.keys() | original_binding['runtime'].keys() if rt.get(k) != original_binding['runtime'].get(k)}
    rows, cmap, gate = original.data(c, pixels=False)
    require(gate == original_binding['data'] and cmap == original_binding['class_map'], 'Dataset binding changed')
    counts = {s: dict(images=len(old.groups_for(v)), crops=len(v)) for s, v in rows.items()}
    require(counts == dict(train=dict(images=4246, crops=4729), val=dict(images=600, crops=680)), 'Support changed')
    if pixels:
        unique = list({r['image_id']: r for values in rows.values() for r in values}.values())
        for start in range(0, len(unique), 250):
            base.verify_pixels(unique[start:start+250], root=data)
            print(f'Checking images: {min(start+250, len(unique))}/{len(unique)}', flush=True)
    init = intake / 'outputs/tv4/w5/intake_20261102/DINOv3_LP_run01/best_model.pt'
    require(sha(init) == base.R0_SHA, 'Wrong R0 initialization checkpoint')
    vendor = Path(args.vendor).resolve()
    require(old.git_revision(vendor) == base.VENDOR, 'Wrong vendor commit')
    require(not subprocess.check_output(['git', '-C', str(vendor), 'status', '--porcelain',
                                         '--untracked-files=normal'], text=True).strip(), 'Dirty vendor')
    # Keep reference recipe untouched: execution metadata is a separate layer.
    binding = dict(spec=spec, recipe=c, reference_checkpoint_sha256=ref.BEST_SHA,
                   reference_source=original_binding['source'], data=gate, class_map=cmap,
                   runtime=rt, source=source_index(), init_sha256=base.R0_SHA,
                   vendor_commit=base.VENDOR, runtime_difference_from_r7=differences)
    campaign = Path(args.campaign).resolve()
    for protected in (intake, data / 'data', ROOT / 'outputs/tv3_w6', ROOT / 'outputs/post_w6',
                      ROOT / 'outputs/post_w6_r7', ROOT / 'outputs/tv3_r7_replay_20261115'):
        require(not campaign.is_relative_to(protected), 'Campaign overlaps historical artifacts/data')
    return dict(spec=spec, c=c, rows=rows, cmap=cmap, binding=binding, old=old, base=base,
                original=original, init=init, vendor=vendor, intake=intake, data=data,
                campaign=campaign, counts=counts)


def initialized(ctx, device):
    c = copy.deepcopy(ctx['c'])
    c['runtime']['device'] = device
    model, cmap = ctx['base'].initialize(c, ctx['init'], ctx['vendor'], 'cpu', root=ctx['intake'])
    require(cmap == ctx['cmap'], 'R0 class map mismatch')
    payload = torch.load(ctx['init'], map_location='cpu', weights_only=True)
    evidence = verify_r0(model, payload)
    add_head_dropout(model)
    require(verify_r0(model, payload) == evidence, 'Dropout changed R0 weights')
    return model.to(device), evidence


def evaluate(ctx, model, split, tick):
    return ref.evaluate(model, ctx['c'], ctx['rows'][split], ctx['cmap'],
                        ctx['binding']['runtime']['execution_device'], ctx['data'],
                        ctx['base'], ctx['old'], tick)


def snapshot(ctx, folder):
    atomic(folder / 'binding.json', ctx['binding'])
    atomic(folder / 'config.json', ctx['spec'])
    for origin, table, prefix in ((ROOT, ctx['binding']['source'], 'source'),
            (ctx['intake'], ctx['binding']['reference_source']['files'], 'reference_source')):
        for relative, expected in table.items():
            src = ref.confined(origin, relative)
            require(sha(src) == expected, 'Source changed before snapshot')
            dst = folder / prefix / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            require(sha(dst) == expected, 'Source snapshot failed')


def preflight(args):
    ctx = prepare(args, pixels=True)
    output = fresh(ctx['campaign'] / args.receipt)
    output.mkdir(parents=True)
    model, evidence = initialized(ctx, 'cpu')
    history = read(ctx['intake'] / ref.RUN_REL / 'train_log.json')
    observed = sum(row['seconds'] for row in history if row['epoch'] <= 11)
    estimate = dict(reference_completed_epochs=11, reference_training_seconds=observed,
                    proposed_cap_seconds=ctx['spec']['campaign_cap_gpu_hours']*3600,
                    reserved_for_reload_seconds=ctx['spec']['training_reserve_for_reload_seconds'],
                    estimate_only=True, note='Different CPU/OS and live contention can change duration')
    report = dict(status='PASS', counts=ctx['counts'], init_verification=evidence, budget_estimate=estimate,
                  source=source_index(), candidate_sha256=sha(args.config),
                  runtime=ctx['binding']['runtime'], gpu_training_started=False,
                  test_opened=False, note='CPU preflight; CUDA and runtime are locked by GPU smoke')
    atomic(output / 'preflight.json', report)
    print(json.dumps(report, indent=2))


def smoke(args):
    ctx = prepare(args, device='cuda')
    campaign = ctx['campaign']
    with ctx['old'].writer_lock(campaign):
        output = fresh(campaign / 'smoke01')
        output.mkdir()
        snapshot(ctx, output)
        with gpu_session(campaign, 'smoke', args.booking, ctx['spec']) as tick:
            model, evidence = initialized(ctx, 'cuda')
            base, old, c = ctx['base'], ctx['old'], ctx['c']
            groups = old.groups_for(ctx['rows']['train'])[:c['parent_batch']]
            sample = [ctx['rows']['train'][i] for g in groups for i in g]
            base.verify_pixels(sample, root=ctx['data'])
            model.train()
            require(model.head.head_dropout.training, 'Dropout disabled during training')
            frozen = {k: p.detach().cpu().clone() for k, p in model.named_parameters() if not p.requires_grad}
            optimizer = base.optimizer_for(model, c)
            scheduler = base.scheduler_for(optimizer, c)
            optimizer.zero_grad(set_to_none=True)
            loss = base.backward_parent_batch(model, ctx['rows']['train'], groups, c, 'cuda', ctx['data'], tick=tick)
            optimizer.step()
            require(math.isfinite(loss), 'Nonfinite smoke loss')
            require(all(torch.equal(p.detach().cpu(), frozen[k]) for k, p in model.named_parameters()
                        if not p.requires_grad), 'Frozen backbone parameters changed')
            model.eval()
            require(not model.head.head_dropout.training, 'Dropout enabled during evaluation')
            indices = groups[0][:c['crop_microbatch']]
            x = base.crop_batch(ctx['rows']['train'], indices, c, ctx['data'], False).to('cuda')
            with torch.inference_mode():
                expected = model(x).cpu()
            atomic(output / 'roundtrip.pt', dict(model=base.cpu_state(model)), checkpoint=True)
            reloaded, _ = initialized(ctx, 'cuda')
            reloaded.load_state_dict(torch.load(output / 'roundtrip.pt', map_location='cpu', weights_only=True)['model'], strict=True)
            reloaded.eval()
            with torch.inference_mode():
                require(torch.equal(expected, reloaded(x).cpu()), 'Strict roundtrip mismatch')
            # source/runtime/data/config frozen here; train re-verifies this exact binding.
            report = dict(status='PASS', binding=ctx['binding'], init_verification=evidence,
                frozen_backbone_unchanged=True, strict_roundtrip=True, train_only=True,
                validation_inference=False, test_opened=False, loss=loss,
                learning_rates=[g['lr'] for g in optimizer.param_groups])
        report['usage_sha256'] = sha(campaign / 'usage.json')
        atomic(output / 'usage.snapshot.json', read(campaign / 'usage.json'))
        require(sha(output / 'usage.snapshot.json') == report['usage_sha256'], 'Smoke ledger snapshot mismatch')
        atomic(output / 'receipt.json', report)
        print(json.dumps(report, indent=2))


def checkpoint(ctx, model_state, epoch, binding):
    return dict(format=FORMAT, spec=ctx['spec'], recipe=ctx['c'], binding=binding,
                class_map=ctx['cmap'], epoch=epoch, model=model_state)


def train_loop(ctx, model, folder, binding, tick, resume=False, evaluate_fn=None, after_epoch=None):
    """Epoch transaction: restore optimizer/scheduler/RNG including dropout on resume."""
    # Match TV1: first sklearn import happens before training RNG is seeded/restored.
    from sklearn import metrics as _metrics
    base, old, c = ctx['base'], ctx['old'], ctx['c']
    evaluate_fn = evaluate_fn or (lambda model, split: evaluate(ctx, model, split, tick))
    optimizer, path = base.optimizer_for(model, c), folder / 'last_model.pt'
    scheduler = base.scheduler_for(optimizer, c)  # c['epochs'] MUST stay 20.
    if resume:
        state = torch.load(path, map_location='cpu', weights_only=True)
        require(state['format'] == FORMAT + '_RESUME' and state['binding'] == binding, 'Resume binding changed')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        old.restore_rng(state['rng'])
    else:
        fresh(path)
        old.seed_all(c['seed'])
        state = dict(format=FORMAT+'_RESUME', binding=binding, epoch=0, history=[],
                     best_score=-1., best_epoch=0, best_state=None, best_predictions=None)
        state.update(model=base.cpu_state(model), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), rng=old.rng_state())
        atomic(path, state, checkpoint=True)
    groups = old.groups_for(ctx['rows']['train'])
    for epoch in range(state['epoch'], ctx['spec']['completed_epochs']):
        require(source_index() == binding['source'], 'Source changed while training')
        if (folder / 'STOP.request').exists():
            raise InterruptedError('STOP.request: stopped at epoch boundary')
        tick()
        started = time.perf_counter()
        model.train()
        rates = [g['lr'] for g in optimizer.param_groups]
        order = list(range(len(groups)))
        random.shuffle(order)
        total = 0.
        print(f'R8 dropout=0.1 epoch={epoch+1}/11 training', flush=True)
        for start in range(0, len(order), c['parent_batch']):
            tick()
            chosen = [groups[i] for i in order[start:start+c['parent_batch']]]
            optimizer.zero_grad(set_to_none=True)
            loss = base.backward_parent_batch(model, ctx['rows']['train'], chosen, c,
                        binding['runtime']['execution_device'], ctx['data'], tick=tick)
            require(math.isfinite(loss), 'Nonfinite training loss')
            optimizer.step()
            total += loss * len(chosen)
            if (start // c['parent_batch'] + 1) % 50 == 0:
                print(f'  trained {min(start+c["parent_batch"],len(groups))}/{len(groups)} images', flush=True)
        results = {s: evaluate_fn(model, s) for s in ('train', 'val')}
        score = results['val']['metrics']['macro_f1']
        require(math.isfinite(score), 'Nonfinite validation metric')
        if score > state['best_score']:
            state.update(best_score=score, best_epoch=epoch+1, best_state=base.cpu_state(model), best_predictions=results)
        scheduler.step()
        state['history'].append(dict(epoch=epoch+1, train_loss_online=total/len(groups), learning_rates=rates,
            seconds=time.perf_counter()-started, train_eval=results['train']['metrics'], validation=results['val']['metrics']))
        state.update(epoch=epoch+1, model=base.cpu_state(model), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), rng=old.rng_state(), latest_predictions=results)
        require(source_index() == binding['source'], 'Source changed during epoch')
        atomic(path, state, checkpoint=True)
        atomic(folder / 'train_log.json', state['history'])
        print(f'R8 epoch={epoch+1} train_CE={results["train"]["metrics"]["image_balanced_crop_ce"]:.6f} '
              f'val_CE={results["val"]["metrics"]["image_balanced_crop_ce"]:.6f} macro_f1={score:.8f} '
              f'best_epoch={state["best_epoch"]}', flush=True)
        if after_epoch:
            after_epoch(state)
    return state


def train(args):
    ctx = prepare(args, device='cuda', pixels=True)
    campaign, folder = ctx['campaign'], ctx['campaign'] / EXPERIMENT
    with ctx['old'].writer_lock(campaign):
        smoke_receipt = read(campaign / 'smoke01/receipt.json')
        require(smoke_receipt['status'] == 'PASS' and smoke_receipt['binding'] == ctx['binding'],
                'Smoke binding differs: config/source/runtime/data must match')
        require(args.accept_gpu_cap_hours == ctx['spec']['campaign_cap_gpu_hours'], 'Confirm agreed cap 3.75h explicitly')
        if args.resume:
            require(folder.is_dir() and not (folder / 'training_complete.json').exists(), 'Cannot resume a completed/absent run')
            require((folder / 'last_model.pt').is_file(), 'No committed checkpoint to resume; retain failed session for review')
            require(read(folder / 'binding.json') == ctx['binding'], 'Training binding changed')
        else:
            fresh(folder).mkdir()
            snapshot(ctx, folder)
        with gpu_session(campaign, 'train', args.booking, ctx['spec'], resume=args.resume) as tick:
            model, init_evidence = initialized(ctx, 'cuda')
            if not args.resume:
                atomic(folder / 'init_verification.json', init_evidence)
            state = train_loop(ctx, model, folder, ctx['binding'], tick, args.resume)
            require(state['epoch'] == 11, 'Not all 11 epochs completed')
            for name, weights, epoch, predictions in (
                    ('best', state['best_state'], state['best_epoch'], state['best_predictions']),
                    ('epoch11', state['model'], 11, state['latest_predictions'])):
                atomic(folder / (name+'.pt'), checkpoint(ctx, weights, epoch, ctx['binding']), checkpoint=True)
                for split in ('train', 'val'):
                    atomic(folder / (name+'.'+split+'.predictions.json'), predictions[split])
                    atomic(folder / (name+'.'+split+'.metrics.json'), predictions[split]['metrics'])
        ctx['original'].plot_history(state['history'], folder / 'plots')
        atomic(folder / 'usage.snapshot.json', read(campaign / 'usage.json'))
        require(sha(folder / 'usage.snapshot.json') == sha(campaign / 'usage.json'), 'Training ledger snapshot mismatch')
        artifact_hashes = {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob('*')
                          if p.is_file() and p.name != 'last_model.pt'}
        report = dict(status='TRAINED_AWAITING_RELOAD', completed_epochs=11, best_epoch=state['best_epoch'],
            checkpoint_sha256={name: sha(folder / (name+'.pt')) for name in ('best','epoch11')},
            training_pid=os.getpid(), artifacts_sha256=artifact_hashes,
            usage_sha256=sha(campaign / 'usage.json'), test_opened=False)
        atomic(folder / 'training_complete.json', report)
        print(json.dumps(report, indent=2))


def reload_run(args):
    ctx = prepare(args, device='cuda', pixels=True)
    campaign, folder = ctx['campaign'], ctx['campaign'] / EXPERIMENT
    done, bound = read(folder / 'training_complete.json'), read(folder / 'binding.json')
    for name, expected in done['artifacts_sha256'].items():
        require(sha(ref.confined(folder, name)) == expected, 'Training artifact changed: '+name)
    require(os.getpid() != done['training_pid'], 'Reload must be a new Python process')
    require({k:v for k,v in bound.items() if k not in ('runtime','runtime_difference_from_r7')} ==
            {k:v for k,v in ctx['binding'].items() if k not in ('runtime','runtime_difference_from_r7')}, 'Reload binding changed')
    same_runtime = bound['runtime'] == ctx['binding']['runtime']
    require(same_runtime or args.allow_runtime_difference, 'Runtime differs; explicit measurement flag required')
    independent = bool(getattr(args, 'replay_output', None))
    accounting = Path(args.replay_output).resolve() if independent else campaign
    if independent:
        require(not accounting.is_relative_to(campaign) and not accounting.is_relative_to(ctx['intake'])
                and not accounting.is_relative_to(ctx['data']/'data'), 'Independent replay output must be separate')
        fresh(accounting).mkdir(parents=True)
    source_ledger_sha = sha(campaign/'usage.json')
    replay_spec = dict(ctx['spec'], campaign_cap_gpu_hours=1.) if independent else ctx['spec']
    with ctx['old'].writer_lock(accounting):
        output = fresh(accounting / args.receipt)
        output.mkdir()
        comparisons = {}
        with gpu_session(accounting, 'independent_replay' if independent else 'reload', args.booking, replay_spec) as tick:
            model, _ = initialized(ctx, 'cuda')
            for name in ('best', 'epoch11'):
                require(sha(folder / (name+'.pt')) == done['checkpoint_sha256'][name], 'Checkpoint checksum changed')
                payload = torch.load(folder / (name+'.pt'), map_location='cpu', weights_only=True)
                require(payload['format'] == FORMAT and payload['binding'] == bound and payload['spec'] == ctx['spec']
                        and payload['recipe'] == ctx['c'] and payload['class_map'] == ctx['cmap'], 'Checkpoint binding changed')
                model.load_state_dict(payload['model'], strict=True)
                before = ref.state_sha(model)
                comparisons[name] = {}
                for split in ('train','val'):
                    result = evaluate(ctx, model, split, tick)
                    atomic(output / (name+'.'+split+'.predictions.json'), result)
                    comparison = ref.compare(read(folder / (name+'.'+split+'.predictions.json')), result)
                    comparisons[name][split] = comparison
                require(ref.state_sha(model) == before, 'Reload mutated weights')
        exact = all(v['max_abs_logit_delta'] == 0 and v['max_crop_probability_delta'] == 0
                    and v['max_image_probability_delta'] == 0 and not v['image_prediction_changes']
                    and not v['crop_prediction_changes'] and all(d == 0 for d in v['metric_deltas'].values())
                    for names in comparisons.values() for v in names.values())
        report = dict(status='PASS' if exact and same_runtime else 'MEASURED_REQUIRES_REVIEW',
            passed=exact and same_runtime, fresh_process=True, runtime=ctx['binding']['runtime'],
            same_runtime=same_runtime, exact_predictions_and_metrics=exact,
            comparisons=comparisons, checkpoint_sha256=done['checkpoint_sha256'], test_opened=False,
            independent_replay=independent, evaluator=getattr(args,'evaluator','TV3'),
            runtime_differences={k:dict(training=bound['runtime'].get(k),actual=ctx['binding']['runtime'].get(k))
                for k in bound['runtime'].keys() | ctx['binding']['runtime'].keys()
                if bound['runtime'].get(k) != ctx['binding']['runtime'].get(k)})
        if independent:
            require(sha(campaign/'usage.json') == source_ledger_sha, 'Original ledger changed')
            for name, expected in done['artifacts_sha256'].items():
                require(sha(ref.confined(folder,name)) == expected, 'Original artifact changed during replay')
            report['original_files_unchanged'] = True
        atomic(output / 'usage.snapshot.json', read(accounting / 'usage.json'))
        report['usage_sha256'] = sha(output / 'usage.snapshot.json')
        atomic(output / 'receipt.json', report)
        print(json.dumps(report, indent=2))
        require(report['passed'] or args.allow_runtime_difference, 'Reload mismatch; retain evidence')


def comparison_table(intake, folder):
    r7 = read(intake / ref.RUN_REL / 'validation.json')['metrics']
    metrics = {name: read(folder / (name+'.val.metrics.json')) for name in ('epoch11', 'best')}
    train = {name: read(folder / (name+'.train.metrics.json')) for name in metrics}
    r6 = dict(accuracy=.865, macro_f1=.8641867348386344)
    return dict(reference='TV1 R7 epoch11', r7=r7,
        r6_reference=dict(**r6,
                          source='TV2 accepted R6; user-supplied reference'),
        results={name: dict(metrics=m, train_metrics=train[name],
                           train_minus_val={k:train[name][k]-m[k] for k in ('accuracy','macro_f1')},
                           delta_vs_r7={k:m[k]-r7[k] for k in ref.METRICS},
                           delta_vs_r6={k:m[k]-r6[k] for k in r6})
                 for name,m in metrics.items()}, selection='PENDING_TV2_REVIEW', test_opened=False)


def package(args):
    # Packaging shares the OS writer lock with training/reload and ledger updates.
    from . import dino_probe
    with dino_probe.writer_lock(Path(args.campaign).resolve()):
        return _package_locked(args)


def _package_locked(args):
    campaign, intake = Path(args.campaign).resolve(), Path(args.intake_root).resolve()
    folder = campaign / EXPERIMENT
    ref.verify_intake(intake)
    report, reload_receipt = read(folder/'training_complete.json'), read(campaign/args.receipt/'receipt.json')
    require(reload_receipt['passed'] and reload_receipt['checkpoint_sha256'] == report['checkpoint_sha256'],
            'Successful matching reload required')
    usage_total(read(campaign/'usage.json'))
    for name, expected in report['checkpoint_sha256'].items():
        require(sha(folder/(name+'.pt')) == expected, 'Checkpoint changed after reload')
    for name, expected in report['artifacts_sha256'].items():
        require(sha(ref.confined(folder, name)) == expected, 'Training artifact changed: '+name)
    require(read(folder/'binding.json')['source'] == source_index(), 'Package source differs from training')
    archive = fresh(campaign / (EXPERIMENT+'.zip'))
    comparison = comparison_table(intake, folder)
    atomic(folder/'comparison.json', comparison)
    included = [p for p in folder.rglob('*') if p.is_file() and p.name not in ('last_model.pt','STOP.request')]
    included += [p for p in (campaign/args.receipt).rglob('*') if p.is_file()]
    included += [campaign/'usage.json', campaign/'smoke01/receipt.json', campaign/'smoke01/usage.snapshot.json']
    require(not any(p.name.endswith('.tmp') for p in included), 'Unresolved temporary artifact')
    index = {p.relative_to(campaign).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(included)}
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in included:
            z.write(p, p.relative_to(campaign).as_posix())
        z.writestr('PACKAGE_CONTENTS.json', json.dumps(index, indent=2))
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, 'ZIP CRC failed')
        for name, entry in index.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == entry['sha256'], 'ZIP payload changed')
    sidecar = fresh(archive.with_suffix('.zip.sha256'))
    sidecar.write_text(sha(archive)+'  '+archive.name+'\n', encoding='ascii')
    print(json.dumps(dict(status='PACKAGED', zip=str(archive), sha256=sha(archive),
                         tv2_independent_replay='PENDING', test_opened=False), indent=2))
