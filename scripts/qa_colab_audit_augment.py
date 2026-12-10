"""Notebook integration, diagnostic figures, and real DINO smoke for C05A."""
import ast
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.training import colab_dino_augment as d
from tests.test_colab_dino import TinyBackbone,fixture
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KIT=ROOT/'outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit'
OUT=ROOT/'reports/colab/C04S_20261119'
QA=ROOT/'outputs/review_colab_C04S_20261119/c05a_qa';QA.mkdir(parents=True,exist_ok=True)
path=ROOT/'notebooks/CameraTrapML_Colab_C05A_AuditAugment.ipynb'
nb=d.read_json(path);codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
for code in codes:ast.parse(code)
c=d.validate_config(d.read_json(ROOT/'configs/colab/C05A.json'))
base=d.read_json(ROOT/'configs/colab/C01S.json')
assert {k for k in base if base[k]!=c[k]}=={'run_id'} and c['augmentation']=='photometric_v1'
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    def local_path(value):
        assert str(value).startswith('/content')
        return root/str(value).removeprefix('/content').lstrip('/')
    env=dict(Path=local_path,hashlib=hashlib,os=os,file_sha=d.sha,json=json,sys=sys,KIT=KIT,WORK=root/'runs',BACKUP=root/'drive')
    exec(compile(next(x for x in codes if x.startswith('TRAINER_SOURCE = ')),'notebook_install','exec'),env)
    assert d.sha(env['TRAINER'])==d.sha(d.__file__)
    exec(compile(next(x for x in codes if x.startswith('PRESETS = ')),'notebook_config','exec'),env)
    assert env['config']==c and env['RESUME'] is False
    for action in ('check','smoke','train','replay'):
        cmd=env['command'](action);assert cmd[2]==str(env['TRAINER']) and cmd[3]==action
        assert cmd[cmd.index('--kit-root')+1]==str(KIT)
    plot_code=next(x for x in codes if 'PLOTTER_SOURCE = ' in x)
    parsed=ast.parse(plot_code)
    constants={x.targets[0].id:ast.literal_eval(x.value) for x in parsed.body if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id in ('PLOTTER_SOURCE','EXPECTED_PLOTTER_SHA')}
    assert hashlib.sha256(constants['PLOTTER_SOURCE'].encode()).hexdigest()==constants['EXPECTED_PLOTTER_SHA']
    plot_env={'__name__':'plot_qa'};exec(compile(constants['PLOTTER_SOURCE'],'plotter','exec'),plot_env)
    # Synthetic fixture specifically checks epoch-zero export and chart provenance.
    rs=fixture(root);tc=dict(c,run_id='COLAB_QA_ONLY',epochs=3,warmup_epochs=1,patience=5,workers=0,parent_batch=3,num_threads=1)
    torch.set_num_threads(1);d.seed_all(43);tiny=d.Classifier(TinyBackbone(),tc)
    state=d.train_loop(tiny,root,rs,tc,{str(i):str(i) for i in range(8)},root/'synthetic',dict(config=tc,code_sha256=d.sha(d.__file__)),{'device':'cpu'})
    plot_env['render_history_file'](root/'synthetic/train_log.json',QA/'synthetic_plots','QA ONLY — SYNTHETIC FIXTURE')
    p=d.read_json(QA/'synthetic_plots/training_history_provenance.json')
    assert p['epochs'][0]==0 and p['source_initial_metrics_sha256']==d.sha(root/'synthetic/initial_metrics.json')
    assert p['best_epoch']==state['best_epoch'] and p['best_epoch']>0

rt=d.runtime('cpu',c);rows,cmap,_=d.load_data(KIT,pixels=False);bound=d.binding(KIT,c)
model=d.load_model(KIT,c,'cpu');smoke=d.smoke(model,KIT,rows,c,cmap,'cpu',bound,rt,QA)
assert smoke['status']=='PASS'

# Actual images to inspect the recipe. Never modify stored crops or labels.
examples=[]
for label in (0,4,6):examples.append(next(r for r in rows['train'] if r['class_id']==label))
fig,axes=plt.subplots(3,4,figsize=(12,8))
mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
for row,axrow in zip(examples,axes):
    with Image.open(KIT/row['path']) as im:
        for j,ax in enumerate(axrow):
            d.seed_all(100+j);t=d.transform('none' if j==0 else 'photometric_v1')(im.convert('RGB'))
            ax.imshow((t*std+mean).permute(1,2,0).clamp(0,1).numpy());ax.axis('off')
            ax.set_title(('Eval reference' if j==0 else f'Augmentation {j}')+'\n'+row['label'],fontsize=8)
fig.suptitle('C05A: TRAIN IMAGE AUGMENTATION PREVIEW — NO TRAINING RESULT',fontsize=12)
fig.tight_layout(rect=(0,0,1,.95));fig.savefig(QA/'augmentation_preview.png',dpi=140);plt.close(fig)

# Error contact sheet for visual quality review, largest crop for each parent.
run=ROOT/'outputs/review_colab_C04S_20261119/intake/COLAB_C04S_dropout03_seed43'
pred=d.read_json(run/'validation.json')['predictions'];by_id=defaultdict(list)
for r in rows['val']:by_id[r['image_id']].append(r)
errors=sorted([p for p in pred if p['true_class']!=p['predicted_class']],key=lambda p:-max(p['scores']))[:12]
short=['muntjac','rabbit','sambar','serow','common civet','masked civet','pheasant','wild pig']
fig,axes=plt.subplots(3,4,figsize=(14,10))
for ax,p in zip(axes.ravel(),errors):
    crop=max(by_id[p['image_id']],key=lambda r:r['crop_size'][0]*r['crop_size'][1])
    with Image.open(KIT/crop['path']) as im:ax.imshow(im.copy())
    ax.axis('off');ax.set_title(f"{p['image_id'][:8]} | score {max(p['scores']):.3f}\nLabel: {short[p['true_class']]} → Pred: {short[p['predicted_class']]}",fontsize=9)
fig.suptitle('C04S VALIDATION ERRORS — highest scores, largest crop per parent',fontsize=13)
fig.tight_layout(rect=(0,0,1,.95));fig.savefig(OUT/'validation_error_examples.png',dpi=140);plt.close(fig)
d.write_json(OUT/'C05A_QA.json',dict(status='PASS',notebook_sha256=d.sha(path),notebook_bytes=path.stat().st_size,
    code_cells=len(codes),trainer_sha256=d.sha(d.__file__),code_tests_passed=6,
    changed_training_factor='train-only photometric_v1 relative to C01S',default_config=c,
    embedded_source_config_commands_pass=True,epoch_zero_export_plot_provenance_pass=True,
    real_backbone_cpu_smoke=smoke,full_training_executed=False,synthetic_fixture_only=True,
    colab_runtime_executed=False,test_evaluated=False))
print('C05A QA PASS',OUT/'C05A_QA.json')
