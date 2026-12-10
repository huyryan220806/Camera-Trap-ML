"""Audit the supplied C01 result without executing its Python or evaluating Test."""
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from src.training import colab_dino as d

RUN=ROOT/'outputs/review_colab_C01_20261118/intake/COLAB_C01_seed43'
KIT=ROOT/'outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit'
OUT=ROOT/'reports/colab/C01_20261118'
OUT.mkdir(parents=True,exist_ok=True)
rows=[json.loads(s) for s in (KIT/'data/val.jsonl').read_text(encoding='utf-8').splitlines()]
cmap=d.read_json(KIT/'data/class_map.json')
bound=d.read_json(RUN/'binding.json')
config=d.validate_config(d.read_json(RUN/'config.json'))
assert bound['config']==config
assert bound['code_sha256']==d.sha(RUN/'colab_train.py')==d.sha(KIT/'colab_train.py')
assert bound['dataset_sha256']==d.sha(KIT/'data/dataset.json')
assert bound['class_map_sha256']==d.sha(KIT/'data/class_map.json')
assert bound['init_sha256']==d.R0_SHA
assert d.sha(RUN/'best_model.pt')==(RUN/'best_model.sha256').read_text().strip()
ck=torch.load(RUN/'best_model.pt',map_location='cpu',weights_only=True)
assert ck['format']==d.FORMAT and ck['binding']==bound and ck['class_map']==cmap and ck['config']==config
assert all(torch.isfinite(t).all().item() for t in ck['model'].values() if torch.is_floating_point(t))
initial=torch.load(KIT/'weights/R0_best.pt',map_location='cpu',weights_only=True)
state={**{'backbone.'+k:v for k,v in initial['backbone'].items()},**{'head.'+k:v for k,v in initial['head'].items()}}
assert state.keys()==ck['model'].keys()
assert all(t.shape==ck['model'][k].shape for k,t in state.items())
allowed=('backbone.blocks.10.','backbone.blocks.11.','backbone.norm.','head.')
changed=[k for k,t in state.items() if not torch.equal(t,ck['model'][k])]
assert changed and all(k.startswith(allowed) for k in changed),changed
v=d.read_json(RUN/'validation.json')
assert v['crop_ids']==[r['crop_id'] for r in rows]
actual=d.metrics_from_logits(torch.tensor(v['crop_logits']),rows,cmap)
assert actual['confusion_matrix']==v['confusion_matrix']
for key in ('image_balanced_crop_ce','accuracy','macro_f1'):
    assert abs(actual['metrics'][key]-v['metrics'][key])<1e-6,key
assert [r['image_id'] for r in actual['predictions']]==[r['image_id'] for r in v['predictions']]
assert [r['predicted_class'] for r in actual['predictions']]==[r['predicted_class'] for r in v['predictions']]
assert max(abs(a-b) for x,y in zip(actual['predictions'],v['predictions']) for a,b in zip(x['scores'],y['scores']))<1e-6
h=d.read_json(RUN/'train_log.json')
best=max(h,key=lambda r:r['validation']['macro_f1'])
assert ck['epoch']==best['epoch']==15
assert v['metrics']==best['validation']
replay=d.read_json(sorted(RUN.glob('replay_*.json'))[-1])
assert replay['status']=='PASS' and replay['metrics']==v['metrics'] and replay['test_evaluated'] is False
done=d.read_json(RUN/'completion.json')
assert done['test_evaluated'] is False and done['completed_epochs']==len(h)==20
wrong=[r for r in v['predictions'] if r['true_class']!=r['predicted_class']]
lookup={r['image_id']:r for r in rows}
errors=[]
for p in sorted(wrong,key=lambda r:max(r['scores']),reverse=True):
    m=lookup[p['image_id']]
    errors.append(dict(image_id=p['image_id'],seq_id=m['seq_id'],location=m['location'],
        true_label=cmap[str(p['true_class'])],predicted_label=cmap[str(p['predicted_class'])],
        max_softmax_score=max(p['scores']),true_class_score=p['scores'][p['true_class']]))
with (OUT/'validation_errors.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(errors[0]));w.writeheader();w.writerows(errors)
matrix=v['confusion_matrix']
pairs=sorted([dict(true_label=cmap[str(i)],predicted_label=cmap[str(j)],count=n)
              for i,row in enumerate(matrix) for j,n in enumerate(row) if i!=j and n],key=lambda r:-r['count'])
summary=dict(status='PASS',archive_sha256=d.sha(Path('C:/Users/loval/Downloads/COLAB_C01_seed43_result_20261118T162540.zip')),
    best_model_sha256=d.sha(RUN/'best_model.pt'),original_code_sha256=bound['code_sha256'],
    checkpoint_epoch=ck['epoch'],best_epoch=best,minimum_val_ce_epoch=min(h,key=lambda r:r['validation']['image_balanced_crop_ce'])['epoch'],
    train_val_accuracy_gap_pp=100*(best['train_eval']['accuracy']-best['validation']['accuracy']),
    errors=len(wrong),correct=600-len(wrong),errors_with_score_at_least_090=sum(max(r['scores'])>=.9 for r in wrong),
    train_eval_seconds_excluding_checkpoint_plot_drive=sum(r['seconds'] for r in h),
    frozen_tensors_unchanged=True,updated_tensor_count=len(changed),
    zero_lr_epochs=[r['epoch'] for r in h if all(lr==0 for lr in r['learning_rates'])],
    colab_replay_status=replay['status'],colab_replay_max_abs_logit_delta=replay['max_abs_logit_delta'],
    local_audit='Recomputed metrics from saved crop logits; checked safe checkpoint tensors, hashes, IDs and freezing. Not a fresh model inference replay.',
    completion_replay_field_is_stale=done.get('replay')=='PENDING',test_evaluated=False,
    confusion_pairs=pairs,per_class=v['per_class'])
d.write_json(OUT/'audit.json',summary)
print(json.dumps({k:v for k,v in summary.items() if k not in ('best_epoch','per_class','confusion_pairs')},indent=2))
print('TOP ERRORS',pairs[:5])
