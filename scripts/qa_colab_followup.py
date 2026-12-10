"""Execute notebook setup/config cells in temporary local paths, never train."""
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

path=ROOT/'notebooks/CameraTrapML_Colab_C01_Followup.ipynb'
nb=json.loads(path.read_text(encoding='utf-8'))
codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
for text in codes:ast.parse(text)
install=next(c for c in codes if c.startswith('TRAINER_SOURCE = '))
configure=next(c for c in codes if c.startswith('PRESETS = '))
kit=ROOT/'outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit'
original_sha=d.sha(kit/'colab_train.py')
assert original_sha=='62e8159db3ed06ca0afeee8c51a81d83ee730049c051a55eefeb2762268a99b1'
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    def local_path(value):
        assert str(value).startswith('/content')
        return root/str(value).removeprefix('/content').lstrip('/')
    env=dict(Path=local_path,hashlib=hashlib,os=os,file_sha=d.sha,
             json=json,sys=sys,KIT=kit,WORK=root/'runs',BACKUP=root/'drive/runs')
    exec(compile(install,'notebook_install','exec'),env)
    assert env['TRAINER'].read_bytes()==(ROOT/'src/training/colab_dino.py').read_bytes()
    exec(compile(install,'notebook_install_repeat','exec'),env)
    for name in ('C01S','C03S','C02S'):
        text=configure.replace("EXPERIMENT = 'C01S'",f"EXPERIMENT = '{name}'",1)
        exec(compile(text,'notebook_config_'+name,'exec'),env)
        c=d.validate_config(env['config'])
        assert c==d.read_json(ROOT/f'configs/colab/{name}.json')
        assert d.read_json(env['CONFIG_PATH'])==c
        for action in ('check','smoke','train','replay'):
            cmd=env['command'](action)
            assert cmd[2]==str(env['TRAINER']) and cmd[3]==action
            assert cmd[cmd.index('--kit-root')+1]==str(kit)
            assert cmd[cmd.index('--config')+1]==str(env['CONFIG_PATH'])
    presets=env['PRESETS']
    base=presets['C01S']
    for name,expected in [('C03S',{'run_id','head_dropout'}),('C02S',{'run_id','trainable_blocks'})]:
        assert {k for k,v in base.items() if v!=presets[name][k]}==expected
    # Edited installed source is rejected rather than silently overwritten.
    env['TRAINER'].write_bytes(b'local edit')
    try:exec(compile(install,'notebook_install_edited','exec'),env)
    except AssertionError:pass
    else:raise AssertionError('Modified patch should have been rejected')
assert d.sha(kit/'colab_train.py')==original_sha
out=ROOT/'reports/colab/C01_20261118/notebook_qa.json'
d.write_json(out,dict(status='PASS',notebook_sha256=d.sha(path),notebook_bytes=path.stat().st_size,
    cells=len(nb['cells']),code_cells=len(codes),trainer_sha256=d.sha(ROOT/'src/training/colab_dino.py'),
    original_kit_trainer_unchanged=True,checks=['all code cells AST','embedded source byte equality',
    'idempotent install','reject modified trainer','three config files exact','one factor per ablation',
    'check/smoke/train/replay commands point to new source and original kit'],
    full_training_executed=False,colab_runtime_executed=False,test_evaluated=False))
print('NOTEBOOK QA PASS:',out)
