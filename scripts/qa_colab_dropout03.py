"""Validate the C04S notebook and a tiny real-backbone CPU smoke, never full train."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.training import colab_dino as d

path=ROOT/'notebooks/CameraTrapML_Colab_C04S_Dropout03.ipynb'
nb=json.loads(path.read_text(encoding='utf-8'))
codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
for code in codes:ast.parse(code)
kit=ROOT/'outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit'
source_sha=d.sha(ROOT/'src/training/colab_dino.py')
assert source_sha=='a13ffba1187b8fefcc5628caa7be2d1b47f43025999844351ab43ecbdb725cf6'
base=d.read_json(ROOT/'configs/colab/C01S.json');config=d.validate_config(d.read_json(ROOT/'configs/colab/C04S.json'))
assert {k for k in base if config[k]!=base[k]}=={'run_id','head_dropout'}
assert config['head_dropout']==.3 and config['run_id']=='COLAB_C04S_dropout03_seed43'
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    def local_path(value):
        assert str(value).startswith('/content')
        return root/str(value).removeprefix('/content').lstrip('/')
    env=dict(Path=local_path,os=os,hashlib=hashlib,json=json,sys=sys,file_sha=d.sha,
             KIT=kit,WORK=root/'runs',BACKUP=root/'drive/runs')
    install=next(c for c in codes if c.startswith('TRAINER_SOURCE = '))
    exec(compile(install,'notebook_install','exec'),env)
    assert d.sha(env['TRAINER'])==source_sha
    exec(compile(next(c for c in codes if c.startswith('PRESETS = ')),'notebook_config','exec'),env)
    assert env['config']==config and env['RESUME'] is False
    assert d.read_json(env['CONFIG_PATH'])==config
    for action in ('check','smoke','train','replay'):
        cmd=env['command'](action)
        assert cmd[2]==str(env['TRAINER']) and cmd[3]==action
        assert cmd[cmd.index('--kit-root')+1]==str(kit)
    for i,c in enumerate(codes):
        if 'PLOTTER_SOURCE = ' not in c:continue
        assignments={s.targets[0].id:ast.literal_eval(s.value) for s in ast.parse(c).body
                     if isinstance(s,ast.Assign) and isinstance(s.targets[0],ast.Name) and s.targets[0].id in ('PLOTTER_SOURCE','EXPECTED_PLOTTER_SHA')}
        plot_source=assignments['PLOTTER_SOURCE']
        assert hashlib.sha256(plot_source.encode()).hexdigest()==assignments['EXPECTED_PLOTTER_SHA']
        assert plot_source==(ROOT/'scripts/plot_colab_history.py').read_text(encoding='utf-8')
        namespace={'__name__':'plot_qa'};exec(compile(plot_source,'embedded_plotter','exec'),namespace)
        run=ROOT/'outputs/review_colab_C01S_20261119/intake/COLAB_C01S_seed43'
        before=d.sha(run/'train_log.json')
        paths=namespace['render_history_file'](run/'train_log.json',ROOT/'reports/colab/C01S_20261119/plots','COLAB_C01S_seed43')
        assert d.sha(run/'train_log.json')==before and all(p.is_file() for p in paths)

qa=ROOT/'outputs/review_colab_C01S_20261119/c04s_cpu_smoke';qa.mkdir(parents=True,exist_ok=True)
rt=d.runtime('cpu',config);rows,cmap,_=d.load_data(kit,pixels=False);bound=d.binding(kit,config)
model=d.load_model(kit,config,'cpu')
assert model.dropout.p==.3 and model.n==2
model.train();assert model.dropout.training
model.eval();assert not model.dropout.training
receipt=d.smoke(model,kit,rows,config,cmap,'cpu',bound,rt,qa)
assert receipt['status']=='PASS' and receipt['train_parent_images']==2 and receipt['train_crops']==4
out=ROOT/'reports/colab/C01S_20261119/C04S_QA.json'
d.write_json(out,dict(status='PASS',notebook_sha256=d.sha(path),notebook_bytes=path.stat().st_size,code_cells=len(codes),
    trainer_sha256=source_sha,same_trainer_as_C01S=True,changed_config_keys=['run_id','head_dropout'],head_dropout=.3,
    default_run_id=config['run_id'],embedded_source_and_plotter_match=True,config_command_cells_pass=True,
    cpu_smoke=receipt,full_training_executed=False,colab_runtime_executed=False,test_evaluated=False))
print('C04S NOTEBOOK + REAL BACKBONE CPU SMOKE PASS',out)
