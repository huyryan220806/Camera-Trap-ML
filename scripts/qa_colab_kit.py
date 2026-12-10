"""Local CPU smoke and crop parity; no full training and no test evaluation."""
from pathlib import Path
import ast
import json
import sys
import tempfile
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.training import colab_dino as d

KIT=ROOT/'outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit'
OUT=ROOT/'outputs/handoffs/2026-11-18'
c=d.validate_config(d.read_json(ROOT/'configs/colab/C01.json'))
rt=d.runtime('cpu',c)
rows,cmap,info=d.load_data(KIT,pixels=False)
previous=d.read_json(OUT/'local_qa/COLAB_C01_seed43/preflight.json')
assert previous['status']=='PASS' and previous['binding']['dataset_sha256']==d.sha(KIT/'data/dataset.json')
assert d.sha(KIT/'colab_train.py')==d.sha(d.__file__)
bound=d.binding(KIT,c)

original={}
for p in (ROOT/'data/processed/train_expansion_w6_v1/b2/train.jsonl',ROOT/'data/processed/comparison_v1/b2/val.jsonl'):
    for line in p.read_text(encoding='utf-8').splitlines():
        row=json.loads(line);original[row['crop_id']]=row
tf=d.transform();parity=0
for row in rows['train'][:8]+rows['val'][:8]:
    old=original[row['crop_id']]
    with Image.open(ROOT/old['quality']['local_path']) as im:old_crop=im.convert('RGB').crop(tuple(old['bbox_xyxy']))
    with Image.open(KIT/row['path']) as im:new_crop=im.convert('RGB')
    assert old_crop.tobytes()==new_crop.tobytes()
    for flip in (False,True):
        a=old_crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else old_crop
        b=new_crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else new_crop
        assert torch.equal(tf(a),tf(b))
        parity+=1
print('Original-image vs portable-crop tensor parity:',parity,'PASS',flush=True)

nb=d.read_json(ROOT/'notebooks/CameraTrapML_Colab_Train.ipynb')
code_cells=0
for cell in nb['cells']:
    if cell['cell_type']=='code':
        ast.parse(''.join(cell['source']));assert cell['outputs']==[];code_cells+=1
assert nb['nbformat']==4

model=d.load_model(KIT,c,'cpu')
assert len(model.backbone.blocks)==12 and model.backbone.embed_dim==384
assert model.head.in_features==384 and model.head.out_features==8
folder=OUT/'local_qa/real_backbone_cpu';folder.mkdir(parents=True,exist_ok=True)
receipt=d.smoke(model,KIT,rows,c,cmap,'cpu',bound,rt,folder)
print('Real DINOv3 CPU smoke:',receipt['status'],receipt['train_parent_images'],'images',receipt['train_crops'],'crops',flush=True)

qa=dict(status='PASS',date='2026-11-18',source_sha256=d.sha(d.__file__),notebook_sha256=d.sha(ROOT/'notebooks/CameraTrapML_Colab_Train.ipynb'),
        notebook_code_cells_syntax_checked=code_cells,unit_tests=8,unit_test_log='colab_tests.log',
        original_vs_png_tensor_parity_cases=parity,all_crop_file_and_pixels_preflight=previous['status'],
        dataset_sha256=d.sha(KIT/'data/dataset.json'),dataset_counts=info['counts'],real_backbone_cpu_smoke=receipt,
        full_training_performed=False,colab_runtime_executed=False,test_images_evaluated=False,
        chart_layout_qa_source='Existing historical R7 log, NOT new Colab results',
        limits=['GPU smoke must PASS in the user Colab runtime.','Default FP32 is locally tested; mixed precision is optional and requires its own smoke.',
                'Exact resume verified on same-runtime synthetic fixtures. Hardware/runtime changes are recorded, not bitwise reproduction.'])
d.write_json(OUT/'IMPLEMENTATION_QA.json',qa)
print('IMPLEMENTATION_QA.json PASS',flush=True)
