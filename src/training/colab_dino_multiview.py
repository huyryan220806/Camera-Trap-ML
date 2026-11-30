"""C07TTA: fixed four-view C05A inference, resumable validation and fresh replay."""
import argparse
from pathlib import Path
import sys
import time
import torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from torchvision.transforms import v2,InterpolationMode
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
try: import colab_base as d
except ImportError: from src.training import colab_dino_augment as d

VIEWS=((256,False),(256,True),(384,False),(384,True))
CHECKPOINT_SHA='041ea0c96d77f26544b11c515370bdb3496f928eb7c2d5f9add61e1e9e1e5351'

class ViewDataset(Dataset):
    def __init__(self,root,rows,size,flip):
        self.root,self.rows,self.flip=Path(root),rows,flip
        self.tf=v2.Compose([v2.ToImage(),v2.Resize((size,size),interpolation=InterpolationMode.BILINEAR,antialias=True),
                            v2.ToDtype(torch.float32,scale=True),v2.Normalize([.485,.456,.406],[.229,.224,.225])])
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];path=self.root/r['path']
        d.require(d.sha(path)==r['sha256'],'Crop hash changed')
        with Image.open(path) as im:
            x=im.convert('RGB')
            if self.flip:x=x.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            return self.tf(x)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kit-root',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--replay',action='store_true');ap.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    d.require(d.sha(a.checkpoint)==CHECKPOINT_SHA,'Expected verified C05A checkpoint')
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);c=ck['config']
    rt=d.runtime(a.device,c);rows,cmap,_=d.load_data(a.kit_root);bound=d.binding(a.kit_root,c)
    d.require(ck['binding']['dataset_sha256']==bound['dataset_sha256'],'Dataset mismatch')
    binding=dict(checkpoint_sha256=CHECKPOINT_SHA,dataset_sha256=bound['dataset_sha256'],code_sha256=d.sha(__file__),
                 base_code_sha256=d.sha(d.__file__),views=[list(x) for x in VIEWS],runtime=rt,batch=16,
                 aggregation='equal mean of crop softmax scores across fixed views, then equal mean per parent',test_evaluated=False)
    bp=a.out/'binding.json'
    if bp.exists():d.require(d.read_json(bp)==binding,'Run binding changed')
    else:d.write_json(bp,binding)
    model=d.load_model(a.kit_root,c,a.device);model.load_state_dict(ck['model'],strict=True);model.eval();model.requires_grad_(False)
    scores=[];results=[];view_replay=[]
    if a.replay:d.require((a.out/'summary.json').is_file(),'Run all views before replay')
    for size,flip in VIEWS:
        name=f's{size}_flip{int(flip)}';path=a.out/f'{name}.json';receipt=a.out/f'{name}.sha256'
        if receipt.exists() and not a.replay:
            d.require(d.sha(path)==receipt.read_text().strip(),'View result changed')
            result=d.read_json(path)
        else:
            loader=DataLoader(ViewDataset(a.kit_root,rows['val'],size,flip),batch_size=16,shuffle=False,num_workers=0)
            logits=[]
            if a.device=='cuda':torch.cuda.synchronize()
            start=time.monotonic()
            with torch.inference_mode():
                for i,x in enumerate(loader):
                    logits.append(model(x.to(a.device)).float().cpu())
                    if (i+1)%10==0:print(name,min((i+1)*16,len(rows['val'])),'/',len(rows['val']),flush=True)
            if a.device=='cuda':torch.cuda.synchronize()
            result=d.metrics_from_logits(torch.cat(logits),rows['val'],cmap)
            result['seconds_decode_transform_inference']=time.monotonic()-start
            if a.replay:
                d.require(path.is_file() and receipt.is_file() and d.sha(path)==receipt.read_text().strip(),'Missing/changed replay reference')
                previous=d.read_json(path)
                delta=float((torch.tensor(result['crop_logits'])-torch.tensor(previous['crop_logits'])).abs().max())
                d.require(delta<=1e-5 and result['crop_ids']==previous['crop_ids'],'Same-runtime replay logits changed')
                d.require([(r['image_id'],r['predicted_class']) for r in result['predictions']]==[(r['image_id'],r['predicted_class']) for r in previous['predictions']],'Replay predictions changed')
                view_replay.append(dict(view=name,max_abs_logit_delta=delta))
            else:
                d.write_json(path,result);receipt.write_text(d.sha(path)+'\n')
        d.require(result['crop_ids']==[r['crop_id'] for r in rows['val']],'Crop order changed')
        scores.append(torch.tensor(result['crop_logits'],dtype=torch.float64).softmax(-1));results.append(result)
    if a.reference:
        reference=d.read_json(a.reference)
        delta=float((torch.tensor(results[0]['crop_logits'])-torch.tensor(reference['crop_logits'])).abs().max())
        # Cross-version GPU kernels need not reproduce every logit bitwise.
        # Do not hide a strict-tolerance miss: record it separately from metric/prediction parity.
        d.require(results[0]['crop_ids']==reference['crop_ids'],'Reference crop order changed')
        d.require([(r['image_id'],r['true_class'],r['predicted_class']) for r in results[0]['predictions']]==[(r['image_id'],r['true_class'],r['predicted_class']) for r in reference['predictions']],'Baseline predictions changed')
        d.require(all(abs(results[0]['metrics'][k]-reference['metrics'][k])<1e-6 for k in reference['metrics']),'Baseline metrics changed')
    else:delta=None
    presets={'baseline_256':[0],'flip_256':[0,1],'scale_384':[2],'four_view_primary':[0,1,2,3]}
    summary={}
    for name,indices in presets.items():
        # log of the averaged scores is used only to reuse the unchanged metric contract.
        avg=torch.stack([scores[i] for i in indices]).mean(0).clamp_min(1e-300)
        result=d.metrics_from_logits(avg.log(),rows['val'],cmap)
        if not a.replay:d.write_json(a.out/f'{name}_validation.json',result)
        old={r['image_id']:r for r in results[0]['predictions']}
        summary[name]=dict(metrics=result['metrics'],
            fixed=sum(old[r['image_id']]['predicted_class']!=r['true_class'] and r['predicted_class']==r['true_class'] for r in result['predictions']),
            regressions=sum(old[r['image_id']]['predicted_class']==r['true_class'] and r['predicted_class']!=r['true_class'] for r in result['predictions']),
            seconds_decode_transform_inference=sum(results[i]['seconds_decode_transform_inference'] for i in indices))
    if a.replay:
        previous=d.read_json(a.out/'summary.json')
        d.require(all(abs(summary[n]['metrics'][k]-previous['results'][n]['metrics'][k])<1e-6 for n in summary for k in summary[n]['metrics']),'Aggregated metrics changed')
        d.write_json(a.out/'replay.json',dict(status='PASS',scope='Fresh same-runtime inference of all 4 views',views=view_replay,
                     metrics=summary['four_view_primary']['metrics'],checkpoint_sha256=CHECKPOINT_SHA,test_evaluated=False))
    else:
        d.write_json(a.out/'summary.json',dict(results=summary,primary='four_view_primary',baseline_max_logit_delta=delta,
                     baseline_strict_logit_check='PASS' if delta is not None and delta<1e-4 else 'FLOAT_DRIFT_ABOVE_1e-4',
                     baseline_all_predictions_and_metrics_match=True,
                     test_evaluated=False,training_performed=False,binding=binding))
    print(summary,flush=True)

if __name__=='__main__':main()
