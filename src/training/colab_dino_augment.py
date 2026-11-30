"""C05 augmentation trainer, isolated from C01/C01S/C04S artifacts.
Based on pinned colab_dino a13ffba1; train-only photometric augmentation + epoch-zero audit.

Only train/val are supported. Checkpoints commit at epoch boundaries; a partial
epoch replays. Google Drive copies are versioned and verified before publication.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import copy
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import uuid
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision.transforms import v2, InterpolationMode
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

FORMAT='CAMERATRAP_COLAB_V1'
R0_SHA='acbe32252af4db420b7d6be4124b5273eadd81fff59620678d1f472413c0fbc3'
VENDOR='6876159a11b4df116f30f667f8c9888617df0751'
DEFAULT=dict(run_id='COLAB_C01_seed43',seed=43,epochs=20,patience=5,trainable_blocks=2,
             backbone_lr=1e-5,head_lr=1e-4,weight_decay=.01,head_dropout=0.,label_smoothing=0.,
             parent_batch=16,crop_microbatch=8,eval_batch=16,workers=2,warmup_epochs=2,
             horizontal_flip=.5,precision='fp32',num_threads=2,augmentation='none')

def require(ok,message):
    if not ok: raise ValueError(message)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def write_json(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)

def cpu(v):
    if torch.is_tensor(v):return v.detach().cpu().clone()
    if isinstance(v,dict):return {k:cpu(x) for k,x in v.items()}
    if isinstance(v,list):return [cpu(x) for x in v]
    if isinstance(v,tuple):return tuple(cpu(x) for x in v)
    return v

def save_checkpoint(path,state):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    torch.save(cpu(state),tmp);os.replace(tmp,path)

def validate_config(c):
    require(set(c)==set(DEFAULT),'Unknown/missing config fields: '+str(set(c)^set(DEFAULT)))
    require(isinstance(c['run_id'],str) and re.fullmatch(r'COLAB_[A-Za-z0-9_-]+',c['run_id']), 'Use a new COLAB_... run ID')
    for k,lo,hi in [('seed',0,2**31-1),('epochs',3,100),('patience',1,30),('trainable_blocks',0,12),
                    ('parent_batch',1,128),('crop_microbatch',1,128),('eval_batch',1,128),('workers',0,8),
                    ('warmup_epochs',1,10),('num_threads',1,32)]:
        require(type(c[k]) is int and lo<=c[k]<=hi,'Invalid '+k)
    require(c['warmup_epochs']<c['epochs'],'Warmup must be shorter than training')
    for k,lo,hi in [('backbone_lr',1e-8,1e-2),('head_lr',1e-8,.1),('weight_decay',0,1),
                    ('head_dropout',0,.8),('label_smoothing',0,.3),('horizontal_flip',0,1)]:
        require(type(c[k]) in (int,float) and math.isfinite(c[k]) and lo<=c[k]<=hi,'Invalid '+k)
    require(c['augmentation'] in ('none','photometric_v1'),'Unknown augmentation recipe')
    require(c['precision'] in ('fp32','bf16','fp16'),'Use fp32, bf16 or fp16')
    return c

def runtime(device,c):
    require(device in ('cpu','cuda'),'Explicit device required')
    require(device!='cuda' or torch.cuda.is_available(),'No CUDA GPU. Select a Colab GPU runtime.')
    require(c['precision']!='bf16' or device=='cuda' and torch.cuda.is_bf16_supported(),'bf16 unsupported on this GPU; use fp32/fp16 as a new config')
    require(device!='cpu' or c['precision']=='fp32','CPU checks use fp32')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(c['num_threads'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return dict(python=platform.python_version(),system=platform.system(),torch=str(torch.__version__),
                torchvision=str(torchvision.__version__),numpy=np.__version__,pillow=importlib.metadata.version('Pillow'),
                sklearn=importlib.metadata.version('scikit-learn'),cuda=torch.version.cuda,
                device=device,gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,
                gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory if device=='cuda' else None,
                precision=c['precision'],num_threads=c['num_threads'])

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def rng_state():
    n=np.random.get_state()
    return dict(python=random.getstate(),numpy=[n[0],n[1].tolist(),n[2],n[3],n[4]],torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

def restore_rng(s):
    random.setstate(s['python']);n=s['numpy'];np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(s['torch'])
    if s['cuda'] and torch.cuda.is_available():
        require(len(s['cuda'])==torch.cuda.device_count(),'CUDA device count changed; cannot restore RNG')
        torch.cuda.set_rng_state_all(s['cuda'])

def load_data(root,pixels=False):
    root=Path(root).resolve();info=read_json(root/'data/dataset.json')
    require(info['test_images_included'] is False,'Kit must exclude test images')
    for name,h in info['files_sha256'].items():
        path=(root/'data'/name).resolve();require(path.is_relative_to(root/'data') and sha(path)==h,'Metadata changed: '+name)
    cmap=read_json(root/'data/class_map.json');require(set(cmap)==set(map(str,range(8))),'Class map')
    result={}
    for split,parents,crops in [('train',4246,4729),('val',600,680)]:
        rs=[json.loads(s) for s in (root/'data'/f'{split}.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
        counts=Counter(r['image_id'] for r in rs)
        require(len(rs)==crops and len(counts)==parents and len({r['crop_id'] for r in rs})==crops,'Dataset counts changed')
        for i,r in enumerate(rs):
            require(r['split']==split and cmap[str(r['class_id'])]==r['label'],'Label/split mismatch')
            require(r['parent_crop_count']==counts[r['image_id']] and abs(r['sample_weight']-1/counts[r['image_id']])<1e-12,'Crop weights changed')
            path=(root/r['path']).resolve();require(path.is_relative_to(root/'crops'/split) and path.is_file(),'Missing/unsafe crop: '+r['crop_id'])
            if pixels:
                require(sha(path)==r['sha256'],'Crop bytes changed: '+r['crop_id'])
                with Image.open(path) as im:
                    im.load();require(im.mode=='RGB' and list(im.size)==r['crop_size'],'Invalid crop image')
                if (i+1)%500==0:print(f'Checked {split} crops {i+1}/{crops}',flush=True)
        result[split]=rs
    for key in ('image_id','seq_id','location','source_sha256','source_pixel_sha256'):
        require(not ({r[key] for r in result['train']}&{r[key] for r in result['val']}),'Train/val leakage: '+key)
    return result,cmap,info

def binding(root,c):
    root=Path(root);v=read_json(root/'vendor/source.json')
    require(v['commit']==VENDOR,'Vendor commit changed')
    for name,h in v['files_sha256'].items():
        p=(root/'vendor/dinov3'/name).resolve()
        require(p.is_relative_to((root/'vendor/dinov3').resolve()) and sha(p)==h,'Vendor file changed: '+name)
    require(sha(root/'weights/R0_best.pt')==R0_SHA,'R0 checkpoint hash mismatch')
    return dict(config=c,dataset_sha256=sha(root/'data/dataset.json'),class_map_sha256=sha(root/'data/class_map.json'),
                code_sha256=sha(__file__),vendor=VENDOR,vendor_index_sha256=sha(root/'vendor/source.json'),init_sha256=R0_SHA)

class Classifier(nn.Module):
    def __init__(self,backbone,c):
        super().__init__();self.backbone=backbone;self.head=nn.Linear(384,8)
        self.dropout=nn.Dropout(c['head_dropout']);self.n=c['trainable_blocks']
        backbone.requires_grad_(False)
        if self.n:
            for b in backbone.blocks[-self.n:]:b.requires_grad_(True)
            backbone.norm.requires_grad_(True)
        self.train(False)

    def train(self,mode=True):
        super().train(False);self.training=mode;self.head.train(mode);self.dropout.train(mode)
        if self.n and mode:
            for b in self.backbone.blocks[-self.n:]:b.train(True)
            self.backbone.norm.train(True)
        return self

    def forward(self,x):return self.head(self.dropout(self.backbone.forward_features(x)['x_norm_clstoken']))

def load_model(root,c,device):
    vendor=str((Path(root)/'vendor/dinov3').resolve())
    if vendor not in sys.path:sys.path.insert(0,vendor)
    from dinov3.hub.backbones import dinov3_vits16
    import dinov3
    require(Path(dinov3.__file__).resolve().is_relative_to(Path(vendor)),'A different dinov3 installation was imported')
    payload=torch.load(Path(root)/'weights/R0_best.pt',map_location='cpu',weights_only=True)
    require(payload['format']=='TV3_DINO_LINEAR_V1','Expected verified R0 checkpoint')
    backbone=dinov3_vits16(pretrained=False);backbone.load_state_dict(payload['backbone'],strict=True)
    seed_all(c['seed']);model=Classifier(backbone,c);model.head.load_state_dict(payload['head'],strict=True)
    return model.to(device)

def transform(augmentation='none'):
    require(augmentation in ('none','photometric_v1'),'Unknown augmentation recipe')
    steps=[v2.ToImage(),v2.Resize((256,256),interpolation=InterpolationMode.BILINEAR,antialias=True)]
    if augmentation=='photometric_v1':
        # Preserve the entire locked GT crop. No random crop, erasing, geometry,
        # or fitted normalization. Photometric transforms run before Normalize.
        steps.extend([v2.ColorJitter(brightness=.2,contrast=.2,saturation=.1,hue=0.),
                      v2.RandomGrayscale(p=.1)])
    steps.extend([v2.ToDtype(torch.float32,scale=True),v2.Normalize([.485,.456,.406],[.229,.224,.225])])
    return v2.Compose(steps)

class ParentDataset(Dataset):
    def __init__(self,root,rows,training=False,flip=.5,augmentation='none'):
        self.root=Path(root);self.rows=rows;self.training=training;self.flip=flip
        self.tf=transform(augmentation if training else 'none')
        groups=defaultdict(list)
        for i,r in enumerate(rows):groups[r['image_id']].append(i)
        self.groups=list(groups.values())
    def __len__(self):return len(self.groups)
    def __getitem__(self,index):
        ids=self.groups[index];xs=[]
        for i in ids:
            with Image.open(self.root/self.rows[i]['path']) as im:
                crop=im.convert('RGB')
                if self.training and random.random()<self.flip:crop=crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                xs.append(self.tf(crop))
        return xs,[self.rows[i]['class_id'] for i in ids],ids

def collate(parents):
    xs=[];ys=[];ids=[];ws=[]
    for images,labels,indices in parents:
        xs.extend(images);ys.extend(labels);ids.extend(indices);ws.extend([1/len(images)]*len(images))
    return torch.stack(xs),torch.tensor(ys),torch.tensor(ws),ids,len(parents)

def seed_worker(_):
    s=torch.initial_seed()%2**32;random.seed(s);np.random.seed(s)

def loader(root,rows,c,training,generator=None):
    return DataLoader(ParentDataset(root,rows,training,c['horizontal_flip'],c['augmentation']),batch_size=c['parent_batch'],
                      shuffle=training,num_workers=c['workers'],collate_fn=collate,worker_init_fn=seed_worker,
                      generator=generator or torch.Generator().manual_seed(0),persistent_workers=False,pin_memory=torch.cuda.is_available())

def optimizer_for(model,c):
    norm_ids={id(p) for m in model.modules() if isinstance(m,nn.LayerNorm) for p in m.parameters(recurse=False)}
    buckets={}
    for name,p in model.named_parameters():
        if p.requires_grad:
            lr=c['head_lr'] if name.startswith('head.') else c['backbone_lr']
            decay=0. if name.endswith('.bias') or id(p) in norm_ids else c['weight_decay']
            buckets.setdefault((lr,decay),[]).append(p)
    return torch.optim.AdamW([dict(params=ps,lr=lr,weight_decay=wd) for (lr,wd),ps in buckets.items()],foreach=False)

def scheduler_for(optimizer,c):
    def factor(epoch):
        # LambdaLR applies factor(0) at construction. Training uses indices
        # 0..epochs-1; zero belongs to index epochs, AFTER the final update.
        w=c['warmup_epochs']
        if epoch<w:return (epoch+1)/w
        progress=min(1.,(epoch-w+1)/(c['epochs']-w+1))
        return .5*(1+math.cos(math.pi*progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer,factor)

def backward_batch(model,batch,c,device,scaler):
    xs,ys,weights,_,parents=batch;total=0.
    for start in range(0,len(xs),c['crop_microbatch']):
        stop=start+c['crop_microbatch'];dtype=torch.bfloat16 if c['precision']=='bf16' else torch.float16
        with torch.autocast(device_type=device,dtype=dtype,enabled=c['precision']!='fp32'):
            logits=model(xs[start:stop].to(device,non_blocking=True))
            losses=F.cross_entropy(logits,ys[start:stop].to(device),reduction='none',label_smoothing=c['label_smoothing'])
            loss=(losses*weights[start:stop].to(device)/parents).sum()
        require(bool(torch.isfinite(loss)),'Nonfinite training loss');scaler.scale(loss).backward();total+=float(loss.detach())
    return total

def metrics_from_logits(logits,rows,cmap):
    require(logits.shape==(len(rows),8) and bool(torch.isfinite(logits).all()),'Invalid logits')
    ce=F.cross_entropy(logits,torch.tensor([r['class_id'] for r in rows]),reduction='none')
    scores=logits.softmax(-1);groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['image_id']].append(i)
    truth=[];pred=[];losses=[];records=[]
    for image_id,ids in groups.items():
        labels={rows[i]['class_id'] for i in ids};require(len(labels)==1,'Mixed labels in one parent')
        y=next(iter(labels));s=scores[ids].mean(0);p=int(s.argmax())
        truth.append(y);pred.append(p);losses.append(float(ce[ids].mean()))
        records.append(dict(image_id=image_id,true_class=y,predicted_class=p,scores=s.tolist()))
    return dict(metrics=dict(image_balanced_crop_ce=float(np.mean(losses)),accuracy=float(accuracy_score(truth,pred)),
                   macro_f1=float(f1_score(truth,pred,labels=list(range(8)),average='macro',zero_division=0)),images=len(truth),crops=len(rows)),
                confusion_matrix=confusion_matrix(truth,pred,labels=list(range(8))).tolist(),
                per_class=classification_report(truth,pred,labels=list(range(8)),target_names=[cmap[str(i)] for i in range(8)],output_dict=True,zero_division=0),
                predictions=records,crop_ids=[r['crop_id'] for r in rows],crop_logits=logits.tolist())

def evaluate(model,root,rows,c,cmap,device,tick=lambda:None):
    saved=rng_state();modes=[(m,m.training) for m in model.modules()];model.eval()
    logits=torch.empty((len(rows),8))
    try:
        with torch.inference_mode():
            for xs,_,_,ids,_ in loader(root,rows,c,False):
                tick()
                for start in range(0,len(xs),c['eval_batch']):
                    end=start+c['eval_batch']
                    logits[ids[start:end]]=model(xs[start:end].to(device)).float().cpu()
        return metrics_from_logits(logits,rows,cmap)
    finally:
        restore_rng(saved)
        for m,mode in modes:m.training=mode

def plots(history,folder):
    if not history:return
    saved=rng_state()
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        best=max(history,key=lambda r:r['validation']['macro_f1'])['epoch']
        for name,key,label in [('loss','image_balanced_crop_ce','Cross-entropy'),('accuracy','accuracy','Accuracy (%)'),('macro_f1','macro_f1','Macro-F1 (%)')]:
            fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained');epochs=[r['epoch'] for r in history];scale=1 if name=='loss' else 100
            if name=='loss':ax.plot(epochs,[r['train_loss_online'] for r in history],':',color='#888888',label='Train online objective')
            for split,color,title in [('train_eval','#21664c','Train eval'),('validation','#3376a3','Validation')]:
                ax.plot(epochs,[r[split][key]*scale for r in history],'-o',ms=3,color=color,label=title)
            ax.axvline(best,ls='--',lw=1,color='#b47937',label=f'Best epoch {best}');ax.set(xlabel='Epoch',ylabel=label)
            ax.set_ylim(bottom=0,top=None if name=='loss' else 100);ax.grid(alpha=.2);ax.legend();fig.savefig(folder/f'{name}.png',dpi=160);plt.close(fig)
    finally:restore_rng(saved)

def export_state(state,folder):
    folder=Path(folder);history=state['history'];write_json(folder/'train_log.json',history)
    write_json(folder/'config.json',state['binding']['config']);write_json(folder/'binding.json',state['binding'])
    if 'initial_metrics' in state:write_json(folder/'initial_metrics.json',state['initial_metrics'])
    if history:
        values=[]
        for row in history:
            flat={k:row[k] for k in ('epoch','seconds','train_loss_online')}
            flat.update({split+'_'+k:v for split in ('train_eval','validation') for k,v in row[split].items()})
            flat['learning_rates']=json.dumps(row['learning_rates']);values.append(flat)
        with (folder/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    if state['best_state'] is not None:
        save_checkpoint(folder/'best_model.pt',dict(format=FORMAT,model=state['best_state'],binding=state['binding'],
                    config=state['binding']['config'],class_map=state['class_map'],epoch=state['best_epoch']))
        (folder/'best_model.sha256').write_text(sha(folder/'best_model.pt')+'\n',encoding='ascii')
        write_json(folder/'validation.json',state['best_validation'])
    plots(history,folder/'plots')
    (folder/'PROGRESS.md').write_text(f'# {folder.name}\n\nCompleted epoch: {state["epoch"]}\nBest epoch: {state["best_epoch"]}\n'
        f'Best validation macro-F1: {state["best_score"]}\nSame run ID/config + --resume. Partial epoch is replayed.\n',encoding='utf-8')

class BackupStore:
    def __init__(self,path):self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True)
    def publish(self,checkpoint,epoch):
        h=sha(checkpoint);name=f'checkpoint-e{epoch:04d}-{h[:16]}.pt';dest=self.path/name
        if not dest.exists():
            tmp=self.path/(name+'.'+uuid.uuid4().hex+'.tmp');shutil.copy2(checkpoint,tmp)
            require(sha(tmp)==h,'Drive checkpoint copy failed');os.replace(tmp,dest)
        require(sha(dest)==h,'Backup checksum mismatch')
        index=self.path/'latest.json';old=read_json(index).get('entries',[]) if index.exists() else []
        entries=[dict(file=name,sha256=h,epoch=epoch)]+[e for e in old if e['file']!=name]
        write_json(index,{'entries':entries[:2]})
        for e in entries[2:]:
            p=(self.path/e['file']).resolve()
            if p.parent==self.path.resolve() and p.name.startswith('checkpoint-e') and p.suffix=='.pt':p.unlink(missing_ok=True)
    def restore(self,target):
        errors=[]
        for entry in read_json(self.path/'latest.json')['entries']:
            path=(self.path/entry['file']).resolve()
            if path.parent!=self.path.resolve() or not path.is_file() or sha(path)!=entry['sha256']:
                errors.append(entry['file']);continue
            target=Path(target);target.parent.mkdir(parents=True,exist_ok=True);temp=target.with_name(target.name+'.restore')
            shutil.copy2(path,temp);require(sha(temp)==entry['sha256'],'Restore checksum mismatch');os.replace(temp,target)
            print(f'Restored epoch {entry["epoch"]}; skipped corrupt/missing snapshots: {errors}',flush=True);return entry
        raise ValueError('No valid backup snapshot; preserve Drive files and inspect latest.json')
    def copy_reports(self,folder):
        for pattern in ('*.json','*.csv','*.md','*.sha256','*.py','*.txt','plots/*.png'):
            for p in Path(folder).glob(pattern):
                if p.name in ('smoke.json',):continue
                dest=self.path/'reports'/p.relative_to(folder);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)

@contextmanager
def writer_lock(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);f=(folder/'writer.lock').open('a+b')
    try:
        if os.name=='nt':
            import msvcrt
            f.seek(0);f.write(b'0');f.flush();f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally:f.close()

def train_loop(model,root,rows,c,cmap,folder,bound,rt,backup=None,resume=False,allow_runtime_change=False,
               tick=lambda:None,epoch_callback=lambda state:None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);last=folder/'last_model.pt'
    optimizer=optimizer_for(model,c);scheduler=scheduler_for(optimizer,c)
    device=rt['device'];scaler=torch.amp.GradScaler('cuda',enabled=c['precision']=='fp16')
    gen=torch.Generator().manual_seed(c['seed'])
    if resume:
        if not last.exists():require(backup is not None,'No local checkpoint or Drive backup');backup.restore(last)
        state=torch.load(last,map_location='cpu',weights_only=True)
        require(state['format']==FORMAT+'_RESUME' and state['binding']==bound,'Config/data/code changed; use a NEW run ID. Do not edit a saved checkpoint.')
        changed=state['last_runtime']!=rt
        require(not changed or allow_runtime_change,'Runtime/GPU changed. Set ALLOW_RUNTIME_CHANGE=True to record non-bitwise continuation.')
        model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler']);gen.set_state(state['loader_rng']);restore_rng(state['rng'])
        state['sessions'].append({'runtime':rt,'resumed_epoch':state['epoch'],'runtime_changed':changed,'utc':datetime.now(timezone.utc).isoformat()})
        state['last_runtime']=rt
        # Heal a locally committed epoch whose Drive copy/export was interrupted.
        # Publish before considering early stopping or beginning the next epoch.
        save_checkpoint(last,state)
        if backup:backup.publish(last,state['epoch'])
        export_state(state,folder)
    else:
        require(not last.exists(),'Run exists; use RESUME=True')
        require(backup is None or not (backup.path/'latest.json').exists(),'Drive run exists; resume it or choose NEW run ID')
        seed_all(c['seed'])
        state=dict(format=FORMAT+'_RESUME',binding=bound,class_map=cmap,epoch=0,best_epoch=0,best_score=-1.,bad_epochs=0,
                   best_state=None,best_validation=None,history=[],last_runtime=rt,
                   sessions=[{'runtime':rt,'resumed_epoch':0,'runtime_changed':False,'utc':datetime.now(timezone.utc).isoformat()}])
        state.update(model=cpu(model.state_dict()),optimizer=cpu(optimizer.state_dict()),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),rng=rng_state(),loader_rng=gen.get_state())
        save_checkpoint(last,state)
        if backup:backup.publish(last,0)
    if 'initial_metrics' not in state:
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
    for epoch in range(state['epoch'],c['epochs']):
        if state['bad_epochs']>=c['patience']:break
        tick();started=time.perf_counter();model.train();total=0.;count=0;rates=[g['lr'] for g in optimizer.param_groups]
        require(all(math.isfinite(lr) and lr>0 for lr in rates),'Scheduled training epoch has zero/nonfinite LR')
        print(f'{c["run_id"]} epoch {epoch+1}/{c["epochs"]}',flush=True)
        for batch_index,batch in enumerate(loader(root,rows['train'],c,True,gen)):
            tick();optimizer.zero_grad(set_to_none=True);loss=backward_batch(model,batch,c,device,scaler)
            scaler.unscale_(optimizer)
            require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.requires_grad),'Missing/nonfinite gradient')
            scaler.step(optimizer);scaler.update();total+=loss*batch[-1];count+=batch[-1]
            if (batch_index+1)%50==0:print(f'  train {count} parent images',flush=True)
        print('  full train eval + validation (FP32, no augmentation)',flush=True)
        train=evaluate(model,root,rows['train'],c,cmap,device,tick);val=evaluate(model,root,rows['val'],c,cmap,device,tick)
        score=val['metrics']['macro_f1']
        if score>state['best_score']:
            state.update(best_score=score,best_epoch=epoch+1,bad_epochs=0,best_state=cpu(model.state_dict()),best_validation=val)
        else:state['bad_epochs']+=1
        scheduler.step()
        if device=='cuda':torch.cuda.synchronize()
        state['history'].append(dict(epoch=epoch+1,train_loss_online=total/count,train_eval=train['metrics'],validation=val['metrics'],learning_rates=rates,seconds=time.perf_counter()-started))
        require(sha(__file__)==bound['code_sha256'],'Training source changed while running')
        state.update(epoch=epoch+1,model=cpu(model.state_dict()),optimizer=cpu(optimizer.state_dict()),scheduler=scheduler.state_dict(),
                     scaler=scaler.state_dict(),rng=rng_state(),loader_rng=gen.get_state())
        save_checkpoint(last,state)
        if backup:backup.publish(last,state['epoch'])
        export_state(state,folder)
        if backup:backup.copy_reports(folder)
        print(f'  train acc={train["metrics"]["accuracy"]:.4f}, val acc={val["metrics"]["accuracy"]:.4f}, val F1={score:.6f}, best epoch={state["best_epoch"]}',flush=True)
        epoch_callback(state)
    require(state['best_state'] is not None,'No completed epoch yet')
    export_state(state,folder)
    write_json(folder/'completion.json',{'reason':'early_stopping' if state['bad_epochs']>=c['patience'] else 'max_epochs',
               'completed_epochs':state['epoch'],'best_epoch':state['best_epoch'],'test_evaluated':False,'replay':'PENDING'})
    if backup:backup.copy_reports(folder)
    return state

def smoke(model,root,rows,c,cmap,device,bound,rt,folder):
    selected=list(dict.fromkeys(r['image_id'] for r in rows['train'] if r['parent_crop_count']>1))[:2]
    require(bool(selected),'Need multi-crop smoke example')
    rs=[r for r in rows['train'] if r['image_id'] in selected]
    frozen={n:p.detach().cpu().clone() for n,p in model.named_parameters() if not p.requires_grad}
    head=model.head.weight.detach().clone();model.train();optimizer=optimizer_for(model,c)
    scaler=torch.amp.GradScaler('cuda',enabled=c['precision']=='fp16')
    batch=next(iter(loader(root,rs,dict(c,workers=0),True)))
    optimizer.zero_grad(set_to_none=True);loss=backward_batch(model,batch,c,device,scaler);scaler.unscale_(optimizer)
    require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.requires_grad),'Smoke gradients')
    scaler.step(optimizer);scaler.update();require(not torch.equal(head,model.head.weight),'Head did not update')
    require(all(torch.equal(v,dict(model.named_parameters())[n].detach().cpu()) for n,v in frozen.items()),'Frozen parameter changed')
    model.eval()
    with torch.inference_mode():before=model(batch[0][:1].to(device)).cpu()
    check=Path(folder)/'smoke_reload.pt';save_checkpoint(check,model.state_dict());model.load_state_dict(torch.load(check,map_location='cpu',weights_only=True),strict=True)
    with torch.inference_mode():after=model(batch[0][:1].to(device)).cpu()
    require(torch.equal(before,after),'Smoke checkpoint reload mismatch');check.unlink()
    receipt=dict(status='PASS',binding=bound,runtime=rt,train_parent_images=len(selected),train_crops=len(rs),loss=loss,test_evaluated=False)
    write_json(Path(folder)/'smoke.json',receipt);return receipt

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['check','smoke','train','replay','plot'])
    p.add_argument('--kit-root',default=str(Path(__file__).parent));p.add_argument('--config',required=True)
    p.add_argument('--work-dir',required=True);p.add_argument('--backup-dir');p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--resume',action='store_true');p.add_argument('--allow-runtime-change',action='store_true');p.add_argument('--session-hours',type=float,default=6)
    a=p.parse_args();c=validate_config(read_json(a.config));root=Path(a.kit_root).resolve();folder=Path(a.work_dir)/c['run_id'];folder.mkdir(parents=True,exist_ok=True)
    if a.action=='plot':
        state=torch.load(folder/'last_model.pt',map_location='cpu',weights_only=True);export_state(state,folder);return
    rt=runtime(a.device,c);bound=binding(root,c);rows,cmap,info=load_data(root,pixels=a.action=='check')
    if a.action=='check':
        write_json(folder/'preflight.json',dict(status='PASS',binding=bound,runtime=rt,counts=info['counts'],test_evaluated=False));print('PREFLIGHT PASS');return
    backup=BackupStore(Path(a.backup_dir)/c['run_id']) if a.backup_dir else None
    with writer_lock(folder):
        if a.action in ('smoke','train'):
            pre=read_json(folder/'preflight.json') if (folder/'preflight.json').exists() else {}
            require(pre.get('status')=='PASS' and pre.get('binding')==bound,'Run check for this config before smoke/train')
        if a.action=='train':
            receipt=read_json(folder/'smoke.json') if (folder/'smoke.json').exists() else {}
            require(receipt.get('status')=='PASS' and receipt.get('binding')==bound and receipt.get('runtime')==rt,'Run smoke in this runtime/config before training')
        model=load_model(root,c,a.device)
        if a.action=='smoke':print(json.dumps(smoke(model,root,rows,c,cmap,a.device,bound,rt,folder),ensure_ascii=False));return
        if a.action=='replay':
            if not (folder/'last_model.pt').exists():require(backup is not None,'Need local or backup checkpoint');backup.restore(folder/'last_model.pt')
            state=torch.load(folder/'last_model.pt',map_location='cpu',weights_only=True)
            require(state['binding']==bound and state['best_state'] is not None,'Replay binding/candidate mismatch')
            model.load_state_dict(state['best_state'],strict=True);actual=evaluate(model,root,rows['val'],c,cmap,a.device)
            expected=state['best_validation'];delta=float((torch.tensor(actual['crop_logits'])-torch.tensor(expected['crop_logits'])).abs().max())
            passed=actual['crop_ids']==expected['crop_ids'] and [r['predicted_class'] for r in actual['predictions']]==[r['predicted_class'] for r in expected['predictions']] and delta<=1e-5
            export_state(state,folder);name='replay_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json'
            write_json(folder/name,dict(status='PASS' if passed else 'REVIEW_REQUIRED',max_abs_logit_delta=delta,tolerance=1e-5,
                       metrics=actual['metrics'],runtime=rt,original_runtime=state['last_runtime'],best_epoch=state['best_epoch'],test_evaluated=False))
            if backup:backup.copy_reports(folder)
            print(name,'PASS' if passed else 'REVIEW_REQUIRED',delta);return
        require(math.isfinite(a.session_hours) and 0<a.session_hours<=12,'Session hours must be (0,12]')
        started=time.perf_counter()
        def tick():
            if time.perf_counter()-started>a.session_hours*3600:raise InterruptedError('Session time limit; resume same run from last completed epoch')
            if (folder/'STOP.request').exists():raise InterruptedError('STOP.request; remove this marker before resume')
        shutil.copy2(__file__,folder/'colab_train.py');write_json(folder/'runtime.json',rt)
        (folder/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
        try:train_loop(model,root,rows,c,cmap,folder,bound,rt,backup,a.resume,a.allow_runtime_change,tick)
        except BaseException as exc:
            write_json(folder/'interruption.json',dict(type=type(exc).__name__,error=str(exc),seconds=time.perf_counter()-started,
                       recovery='Resume same ID/config. Partial epoch replays. Last committed checkpoint remains intact.'))
            if backup:backup.copy_reports(folder)
            raise

if __name__=='__main__':main()
