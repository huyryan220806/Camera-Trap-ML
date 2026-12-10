"""TV1 R7: check, audit-r6, smoke, train/resume, evaluate, plot, status.

Run from any working directory. All outputs stay under outputs/post_w6.
This CLI never mutates W6 registry, frozen sources, data or model defaults.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from src.training import dino_post_w6 as d
from src.training import dino_probe as old
from src.training import dino_w6_r6 as base

CAMPAIGN = ROOT/'outputs/post_w6'


def at_root(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT/p


def safe_id(value):
    old.require(re.fullmatch(r'[A-Za-z0-9_-]+', value) is not None, 'Unsafe ID')
    return value


def setup(args, pixels=False, train_only=False):
    c = d.load_config(at_root(args.config))
    rt = d.runtime(c, args.device)
    init, vendor = at_root(args.init_checkpoint), at_root(args.vendor)
    rows, cmap, gate = d.data(c, pixels=pixels, train_only=train_only)
    bound = d.binding(c, gate, cmap, rt, init, vendor)
    return c, rows, cmap, bound, init, vendor


def check(args):
    c, rows, cmap, bound, init, vendor = setup(args, pixels=args.pixels)
    report = dict(status='PASS', training_ready=args.device=='cuda',
                  counts={s:{'images':len(old.groups_for(rs)), 'crops':len(rs)} for s,rs in rows.items()},
                  cuda_available=torch.cuda.is_available(), binding=bound, pixels_checked=args.pixels,
                  init_checkpoint=str(init), vendor=str(vendor), test_opened=False)
    if args.output:
        path=at_root(args.output);old.require(not path.exists(),'Check output exists; choose a new path')
        d.write_json(path,report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


def smoke(args):
    c, rows, cmap, bound, init, vendor = setup(args, train_only=True)
    folder=CAMPAIGN/'smoke'/safe_id(args.attempt)
    with old.writer_lock(CAMPAIGN):
        old.require(not folder.exists(),'Smoke output exists; use a new attempt ID')
        folder.mkdir(parents=True)
        selected=sorted(old.groups_for(rows['train']),key=len,reverse=True)[:c['parent_batch']+3]
        base.verify_pixels([rows['train'][i] for group in selected for i in group])
        report=dict(status='RUNNING',binding=bound,validation_inference=False,test_opened=False)
        try:
            with d.session(CAMPAIGN,args.attempt,'smoke',1,sys.argv) as tick:
                model, model_map=base.initialize(c,init,vendor,args.device)
                old.require(model_map==cmap,'Initialization class map differs')
                model.train();frozen={n:p.detach().cpu().clone() for n,p in model.named_parameters() if not p.requires_grad}
                opt=base.optimizer_for(model,c);tick()
                for start in range(0,len(selected),c['parent_batch']):
                    opt.zero_grad(set_to_none=True)
                    loss=base.backward_parent_batch(model,rows['train'],selected[start:start+c['parent_batch']],c,args.device,tick=tick)
                    old.require(math.isfinite(loss),'Smoke loss non-finite')
                    for name,p in model.named_parameters():
                        old.require((p.grad is not None)==p.requires_grad,'Gradient mask: '+name)
                        if p.grad is not None:
                            old.require(torch.isfinite(p.grad).all().item(),'Non-finite gradient: '+name)
                    opt.step()
                old.require(all(torch.equal(v,dict(model.named_parameters())[n].detach().cpu()) for n,v in frozen.items()),'Frozen weights moved')
                model.eval()
                sample=base.crop_batch(rows['train'],selected[0][:1],c,ROOT,False).to(args.device)
                with torch.inference_mode(): before=model(sample).cpu()
                d.write_checkpoint(folder/'reload_fixture.pt',base.cpu_state(model))
                model.load_state_dict(torch.load(folder/'reload_fixture.pt',map_location='cpu',weights_only=True),strict=True)
                with torch.inference_mode(): after=model(sample).cpu()
                old.require(torch.equal(before,after),'Reload changed logits')
                report.update(status='PASS',frozen_unchanged=True,gradient_mask_valid=True,reload_exact=True,
                              parents=len(selected),crops=sum(map(len,selected)),named_parameters=base.named_mask(model))
        except BaseException as exc:
            report.update(status='FAIL',error=repr(exc));raise
        finally:
            d.write_json(folder/'receipt.json',report)
    print(folder/'receipt.json')


def train(args):
    old.require(args.device=='cuda','Official R7 training requires CUDA')
    old.require(args.attempt=='R7_attempt01','Only registered R7_attempt01; do not start a seed search')
    smoke_path=at_root(args.smoke)
    old.require(smoke_path.is_file(),
        f'Missing smoke receipt: {smoke_path}. Run smoke --attempt R7_smoke01 with the same Python/config/device first; '
        'for another smoke ID, pass --smoke PATH_TO_RECEIPT.')
    smoke_receipt=old.read_json(smoke_path)
    old.require(smoke_receipt.get('status')=='PASS','Smoke did not PASS; inspect its receipt before training')
    c, rows, cmap, bound, init, vendor = setup(args,pixels=True)
    old.require(smoke_receipt['binding']==bound,
                'Need a matching PASS smoke in the SAME config/source/runtime/device')
    folder=CAMPAIGN/'runs'/args.attempt
    with old.writer_lock(CAMPAIGN):
        if args.resume:
            old.require(not (folder/'completion.json').exists(),'Run completed; use evaluate instead of resume')
            old.require(old.read_json(folder/'binding.json')==bound,'Resume data/config/source/runtime differs')
        else:
            old.require(not folder.exists(),'Run exists. Preserve it and use --resume')
            folder.mkdir(parents=True);d.snapshot(folder,bound)
        try:
            with d.session(CAMPAIGN,args.attempt,'train',c['max_gpu_hours'],sys.argv) as tick:
                model, model_map=base.initialize(c,init,vendor,args.device)
                old.require(model_map==cmap,'Class map mismatch')
                # An initialization failure may precede the epoch-0 checkpoint.
                state,result=d.train_epochs(model,c,rows,cmap,folder,bound,
                    args.resume and (folder/'last_model.pt').exists(),tick)
                d.write_json(folder/'completion.json',dict(status='COMPLETED',best_epoch=state['best_epoch'],
                    completed_epochs=state['epoch'],metrics=result['metrics'],test_opened=False,
                    checkpoint_sha256=old.sha(folder/'best_model.pt'),fresh_process_replay='PENDING'))
        except BaseException as exc:
            d.progress(folder,'STOPPED',error=repr(exc));raise
    print(folder)


def audit_r6(args):
    c, rows, cmap, bound, init, vendor=setup(args,pixels=True)
    folder=CAMPAIGN/'audits'/safe_id(args.attempt)
    ref=old.read_json(ROOT/'configs/demo_w6_r6.json')['models']['DINO_W6_R6']
    checkpoint=at_root(args.checkpoint or ref['package']+'/best_model.pt')
    old.require(checkpoint.is_file(),'R6 checkpoint missing. Supply --checkpoint PATH; R7 initialization only needs R0.')
    with old.writer_lock(CAMPAIGN):
        old.require(not folder.exists(),'Audit exists; preserve it and choose a new attempt ID')
        folder.mkdir(parents=True)
        with d.session(CAMPAIGN,args.attempt,'audit_r6',3,sys.argv) as tick:
            model,_,payload=base.load_package(checkpoint,ref['checkpoint_sha256'],vendor,args.device)
            old.require(payload['class_map']==cmap,'R6 class map differs')
            effective=copy.deepcopy(payload['config']);effective['runtime']['device']=args.device
            results={s:d.evaluate(model,effective,rs,cmap,tick) for s,rs in rows.items()}
            d.write_json(folder/'results.json',dict(checkpoint_sha256=ref['checkpoint_sha256'],epoch=payload['epoch'],
               runtime=bound['runtime'],data=bound['data'],results=results,augmentation=False,test_opened=False))
            for split,r in results.items(): print(split, d.compact(r))
    print(folder/'results.json')


def evaluate(args):
    c, rows, cmap, bound, init, vendor=setup(args,pixels=True)
    run=CAMPAIGN/'runs'/safe_id(args.attempt)
    checkpoint=run/'best_model.pt'
    expected=(run/'best_model.sha256').read_text(encoding='ascii').strip()
    old.require(old.sha(checkpoint)==expected,'Checkpoint hash mismatch')
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    old.require(payload['format']==d.FORMAT and payload['binding']==bound and payload['class_map']==cmap,'Evaluation binding differs')
    out=run/('replay_'+safe_id(args.tag)+'.json')
    with old.writer_lock(CAMPAIGN):
        old.require(not out.exists(),'Replay output exists; choose a new --tag')
        with d.session(CAMPAIGN,'replay_'+args.attempt,'evaluate',3,sys.argv) as tick:
            model,_=base.initialize(c,init,vendor,args.device);model.load_state_dict(payload['model'],strict=True)
            actual=d.evaluate(model,c,rows['val'],cmap,tick)
            reference=old.read_json(run/'validation.json')
            labels_equal=[r['y_pred'] for r in actual['image_predictions']]==[r['y_pred'] for r in reference['image_predictions']]
            deltas={k:abs(actual['metrics'][k]-reference['metrics'][k]) for k in ('accuracy','macro_f1','image_balanced_crop_ce')}
            import numpy as np
            a=np.array([r['logits'] for r in actual['crop_predictions']]);b=np.array([r['logits'] for r in reference['crop_predictions']])
            maximum=float(np.max(np.abs(a-b)))
            passed=labels_equal and maximum<=1e-6 and max(deltas.values())<=1e-6
            d.write_json(out,dict(status='PASS' if passed else 'FAIL',checkpoint_sha256=expected,
                metric_deltas=deltas,max_logit_delta=maximum,labels_equal=labels_equal,result=actual,
                evaluator='TV1 fresh process',test_opened=False))
            old.require(passed,'Fresh-process replay differs; see saved receipt')
    print(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    for name in ('check','smoke','train','audit-r6','evaluate'):
        s=sub.add_parser(name)
        s.add_argument('--config',default='configs/post_w6/R7.json')
        s.add_argument('--device',choices=['cuda','cpu'],default='cuda')
        s.add_argument('--init-checkpoint',default='outputs/tv4/w5/intake_20261102/DINOv3_LP_run01/best_model.pt')
        s.add_argument('--vendor',default='outputs/tv4/w5/dinov3_architecture')
        if name=='check': s.add_argument('--pixels',action='store_true');s.add_argument('--output')
        if name in ('smoke','train','evaluate','audit-r6'):
            s.add_argument('--attempt',default={'smoke':'R7_smoke01','audit-r6':'R6_eval01'}.get(name,'R7_attempt01'))
        if name=='train':
            s.add_argument('--resume',action='store_true')
            s.add_argument('--smoke',default='outputs/post_w6/smoke/R7_smoke01/receipt.json')
        if name=='audit-r6': s.add_argument('--checkpoint')
        if name=='evaluate': s.add_argument('--tag',default='01')
    s=sub.add_parser('plot');s.add_argument('--attempt',default='R7_attempt01')
    sub.add_parser('status')
    s=sub.add_parser('reconcile');s.add_argument('--session-id',required=True);s.add_argument('--seconds',required=True,type=float);s.add_argument('--reason',required=True)
    args=p.parse_args()
    if args.action=='status':
        path=CAMPAIGN/'usage.json';print(path.read_text(encoding='utf-8') if path.exists() else 'No post-W6 sessions yet.');return
    if args.action=='reconcile':
        old.require(math.isfinite(args.seconds) and args.seconds>=0,'Invalid elapsed seconds')
        with old.writer_lock(CAMPAIGN):
            path=CAMPAIGN/'usage.json';ledger=old.read_json(path)
            row=next(s for s in ledger['sessions'] if s['id']==args.session_id)
            old.require(row['status']=='RUNNING' and args.seconds>=row['seconds'],'Only settle an interrupted session; cannot trim recorded time')
            row.update(status='RECONCILED_INTERRUPTION',seconds=args.seconds,reconciliation_reason=args.reason)
            d.write_json(path,ledger)
        return
    if args.action=='plot':
        run=CAMPAIGN/'runs'/safe_id(args.attempt)
        with old.writer_lock(CAMPAIGN):
            state=torch.load(run/'last_model.pt',map_location='cpu',weights_only=True)
            old.require(state['format']==d.FORMAT+'_RESUME','Wrong format')
            d.write_history(state,run)
        print(run/'plots');return
    {'check':check,'smoke':smoke,'train':train,'audit-r6':audit_r6,'evaluate':evaluate}[args.action](args)


if __name__=='__main__':
    main()
