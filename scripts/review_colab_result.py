"""Inspect a portable Colab result; never execute code from the submitted ZIP."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from src.training import colab_dino as d


def main():
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('--intake',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--kit',type=Path,default=ROOT/'outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit')
    p.add_argument('--trusted-source',type=Path)
    p.add_argument('--compare',type=Path)
    a=p.parse_args();archive_sha=d.sha(a.archive)
    sidecar=a.archive.with_suffix('.zip.sha256')
    if sidecar.exists():assert archive_sha==sidecar.read_text().split()[0],'ZIP SHA mismatch'
    intake=a.intake.resolve();intake.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.archive) as z:
        names=z.namelist()
        assert len(names)==len(set(names)) and sum(i.file_size for i in z.infolist())<250_000_000
        assert z.testzip() is None,'ZIP CRC failed'
        destinations=set()
        for i in z.infolist():
            rel=PurePosixPath(i.filename)
            assert not rel.is_absolute() and '..' not in rel.parts and '\\' not in i.filename
            dest=(intake/i.filename).resolve()
            assert dest.is_relative_to(intake) and str(dest).lower() not in destinations
            destinations.add(str(dest).lower())
            assert not i.is_dir() and ((i.external_attr>>16)&0o170000)!=0o120000
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():assert hashlib.sha256(z.read(i)).hexdigest()==d.sha(dest),'Intake changed; use a new directory'
            else:
                with z.open(i) as source,dest.open('wb') as target:shutil.copyfileobj(source,target)
    roots=list(intake.glob('*/config.json'));assert len(roots)==1
    run=roots[0].parent;raw_config=d.read_json(run/'config.json')
    if 'augmentation' in raw_config:
        from src.training import colab_dino_augment as validator
        default_source=ROOT/'src/training/colab_dino_augment.py'
    else:
        validator=d;default_source=ROOT/'src/training/colab_dino.py'
    c=validator.validate_config(raw_config)
    assert run.name==c['run_id']
    bound=d.read_json(run/'binding.json');assert bound['config']==c
    assert bound['code_sha256']==d.sha(run/'colab_train.py')==d.sha(a.trusted_source or default_source)
    for key,file in [('dataset_sha256','data/dataset.json'),('class_map_sha256','data/class_map.json'),
                     ('vendor_index_sha256','vendor/source.json'),('init_sha256','weights/R0_best.pt')]:
        assert bound[key]==d.sha(a.kit/file),key
    assert bound['vendor']==d.VENDOR and bound['init_sha256']==d.R0_SHA
    pre=d.read_json(run/'preflight.json');assert pre['status']=='PASS' and pre['binding']==bound
    assert d.sha(run/'best_model.pt')==(run/'best_model.sha256').read_text().strip()
    ck=torch.load(run/'best_model.pt',map_location='cpu',weights_only=True)
    cmap=d.read_json(a.kit/'data/class_map.json')
    assert ck['format']==d.FORMAT and ck['config']==c and ck['binding']==bound and ck['class_map']==cmap
    assert all(torch.isfinite(t).all().item() for t in ck['model'].values() if torch.is_floating_point(t))
    initial=torch.load(a.kit/'weights/R0_best.pt',map_location='cpu',weights_only=True)
    original={**{'backbone.'+k:v for k,v in initial['backbone'].items()},**{'head.'+k:v for k,v in initial['head'].items()}}
    assert original.keys()==ck['model'].keys()
    assert all(t.shape==ck['model'][k].shape for k,t in original.items())
    allowed=('head.',)+(('backbone.norm.',)+tuple(f'backbone.blocks.{i}.' for i in range(12-c['trainable_blocks'],12)) if c['trainable_blocks'] else ())
    changed=[k for k,t in original.items() if not torch.equal(t,ck['model'][k])]
    assert changed and all(k.startswith(allowed) for k in changed)
    rows=[json.loads(s) for s in (a.kit/'data/val.jsonl').read_text().splitlines()]
    v=d.read_json(run/'validation.json');assert v['crop_ids']==[r['crop_id'] for r in rows]
    recalculated=d.metrics_from_logits(torch.tensor(v['crop_logits']),rows,cmap)
    assert recalculated['confusion_matrix']==v['confusion_matrix']
    for k in v['metrics']:assert abs(recalculated['metrics'][k]-v['metrics'][k])<1e-6,k
    for actual,recorded in zip(recalculated['predictions'],v['predictions'],strict=True):
        for k in ('image_id','true_class','predicted_class'):assert actual[k]==recorded[k]
        assert max(abs(x-y) for x,y in zip(actual['scores'],recorded['scores']))<1e-6
    h=d.read_json(run/'train_log.json');best=max(h,key=lambda r:r['validation']['macro_f1'])
    assert ck['epoch']==best['epoch'] and best['validation']==v['metrics']
    assert [r['epoch'] for r in h]==list(range(1,len(h)+1))
    done=d.read_json(run/'completion.json');assert done['completed_epochs']==len(h) and done['best_epoch']==ck['epoch'] and not done['test_evaluated']
    replay=d.read_json(sorted(run.glob('replay_*.json'))[-1])
    assert replay['status']=='PASS' and replay['metrics']==v['metrics'] and replay['best_epoch']==ck['epoch'] and not replay['test_evaluated']
    a.out.mkdir(parents=True,exist_ok=True)
    wrong=[x for x in v['predictions'] if x['true_class']!=x['predicted_class']]
    lookup={r['image_id']:r for r in rows}
    with (a.out/'validation_errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['image_id','seq_id','location','true_label','predicted_label','max_softmax_score']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for x in sorted(wrong,key=lambda x:-max(x['scores'])):
            row=lookup[x['image_id']]
            w.writerow(dict(image_id=x['image_id'],seq_id=row['seq_id'],location=row['location'],true_label=cmap[str(x['true_class'])],
                            predicted_label=cmap[str(x['predicted_class'])],max_softmax_score=max(x['scores'])))
    result=dict(status='PASS',archive_sha256=archive_sha,best_model_sha256=d.sha(run/'best_model.pt'),
        code_sha256=bound['code_sha256'],run_id=c['run_id'],completed_epochs=len(h),best_epoch=best,
        minimum_val_ce_epoch=min(h,key=lambda r:r['validation']['image_balanced_crop_ce'])['epoch'],
        correct=len(v['predictions'])-len(wrong),errors=len(wrong),
        gap_accuracy_pp=100*(best['train_eval']['accuracy']-best['validation']['accuracy']),
        frozen_tensors_unchanged=True,updated_tensor_count=len(changed),
        zero_lr_epochs=[r['epoch'] for r in h if not all(lr>0 for lr in r['learning_rates'])],
        colab_replay=replay['status'],colab_replay_max_logit_delta=replay['max_abs_logit_delta'],
        audit_scope='Hashes, safe checkpoint tensors, freezing, metrics recomputed from saved logits. No fresh inference.',
        test_evaluated=False)
    if a.compare:
        old=d.read_json(a.compare/'validation.json');old_predictions={r['image_id']:r for r in old['predictions']}
        assert set(old_predictions)=={r['image_id'] for r in v['predictions']}
        assert all(old_predictions[r['image_id']]['true_class']==r['true_class'] for r in v['predictions'])
        result['comparison']=dict(reference=a.compare.name,
            metric_delta={k:v['metrics'][k]-old['metrics'][k] for k in ('image_balanced_crop_ce','accuracy','macro_f1')},
            different_predictions=sum(r['predicted_class']!=old_predictions[r['image_id']]['predicted_class'] for r in v['predictions']),
            fixed_errors=sum(r['predicted_class']==r['true_class'] and old_predictions[r['image_id']]['predicted_class']!=r['true_class'] for r in v['predictions']),
            new_errors=sum(r['predicted_class']!=r['true_class'] and old_predictions[r['image_id']]['predicted_class']==r['true_class'] for r in v['predictions']))
    d.write_json(a.out/'audit.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
