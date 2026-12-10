"""Build an isolated trainer extension, preserving the C01S/C04S replay source."""
import ast
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
old=ROOT/'src/training/colab_dino.py'
assert hashlib.sha256(old.read_bytes()).hexdigest()=='a13ffba1187b8fefcc5628caa7be2d1b47f43025999844351ab43ecbdb725cf6'
text=old.read_text(encoding='utf-8')
def replace(before,after):
    global text
    assert text.count(before)==1,before
    text=text.replace(before,after)

replace('"""Portable DINOv3 crop training, isolated from historical R0--R8 artifacts.',
        '"""C05 augmentation trainer, isolated from C01/C01S/C04S artifacts.\nBased on pinned colab_dino a13ffba1; train-only photometric augmentation + epoch-zero audit.')
replace("horizontal_flip=.5,precision='fp32',num_threads=2)",
        "horizontal_flip=.5,precision='fp32',num_threads=2,augmentation='none')")
replace("    require(c['precision'] in ('fp32','bf16','fp16'),'Use fp32, bf16 or fp16')",
        "    require(c['augmentation'] in ('none','photometric_v1'),'Unknown augmentation recipe')\n    require(c['precision'] in ('fp32','bf16','fp16'),'Use fp32, bf16 or fp16')")
replace("def transform():\n    return v2.Compose([v2.ToImage(),v2.Resize((256,256),interpolation=InterpolationMode.BILINEAR,antialias=True),\n                       v2.ToDtype(torch.float32,scale=True),v2.Normalize([.485,.456,.406],[.229,.224,.225])])",
'''def transform(augmentation='none'):
    require(augmentation in ('none','photometric_v1'),'Unknown augmentation recipe')
    steps=[v2.ToImage(),v2.Resize((256,256),interpolation=InterpolationMode.BILINEAR,antialias=True)]
    if augmentation=='photometric_v1':
        # Preserve the entire locked GT crop. No random crop, erasing, geometry,
        # or fitted normalization. Photometric transforms run before Normalize.
        steps.extend([v2.ColorJitter(brightness=.2,contrast=.2,saturation=.1,hue=0.),
                      v2.RandomGrayscale(p=.1)])
    steps.extend([v2.ToDtype(torch.float32,scale=True),v2.Normalize([.485,.456,.406],[.229,.224,.225])])
    return v2.Compose(steps)''')
replace("    def __init__(self,root,rows,training=False,flip=.5):\n        self.root=Path(root);self.rows=rows;self.training=training;self.flip=flip;self.tf=transform()",
        "    def __init__(self,root,rows,training=False,flip=.5,augmentation='none'):\n        self.root=Path(root);self.rows=rows;self.training=training;self.flip=flip\n        self.tf=transform(augmentation if training else 'none')")
replace("ParentDataset(root,rows,training,c['horizontal_flip'])", "ParentDataset(root,rows,training,c['horizontal_flip'],c['augmentation'])")
replace("    write_json(folder/'config.json',state['binding']['config']);write_json(folder/'binding.json',state['binding'])",
        "    write_json(folder/'config.json',state['binding']['config']);write_json(folder/'binding.json',state['binding'])\n    if 'initial_metrics' in state:write_json(folder/'initial_metrics.json',state['initial_metrics'])")
replace("    for epoch in range(state['epoch'],c['epochs']):",
'''    if 'initial_metrics' not in state:
        # Epoch-zero snapshot already exists locally/on Drive. If this audit is
        # interrupted, resume loads R0 from that snapshot and repeats the audit.
        require(state['epoch']==0,'Missing epoch-zero metrics in a trained checkpoint')
        print('Epoch 0 audit: R0 train/validation, eval mode; no optimizer update',flush=True)
        initial_train=evaluate(model,root,rows['train'],c,cmap,device,tick)
        initial_val=evaluate(model,root,rows['val'],c,cmap,device,tick)
        state['initial_metrics']=dict(epoch=0,train_eval=initial_train['metrics'],validation=initial_val['metrics'],
             init_sha256=bound.get('init_sha256'),test_evaluated=False,
             note='R0 before fine-tuning; baseline only, not a trained candidate; evaluation preserves RNG/modes')
        write_json(folder/'initial_metrics.json',state['initial_metrics'])
        save_checkpoint(last,state)
        if backup:backup.publish(last,0)
    for epoch in range(state['epoch'],c['epochs']):''')
ast.parse(text)
path=ROOT/'src/training/colab_dino_augment.py'
path.write_text(text,encoding='utf-8',newline='\n')
print(path,hashlib.sha256(path.read_bytes()).hexdigest())
