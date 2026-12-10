"""Reload a C07P checkpoint in a fresh process and re-evaluate validation images."""
import argparse
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
try:
    import colab_probe as p
except ImportError:
    from src.training import colab_dino_pool_probe as p
d = p.d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--kit-root', type=Path, required=True)
    ap.add_argument('--run', type=Path, required=True); ap.add_argument('--device', default='cuda', choices=['cpu','cuda'])
    ap.add_argument('--feature-batch',type=int,default=32,help='Match the crop batch used for feature extraction')
    a = ap.parse_args(); path = a.run / 'best_model.pt'
    d.require(d.sha(path) == (a.run/'best_model.sha256').read_text().strip(), 'Checkpoint SHA mismatch')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    d.require(ck['format'] == p.FORMAT, 'Not a C07P checkpoint')
    d.require(ck['binding'] == d.read_json(a.run/'binding.json'), 'Checkpoint/run binding mismatch')
    d.require(ck['binding']['code_sha256'] == d.sha(p.__file__), 'Probe source mismatch')
    c = dict(d.DEFAULT, trainable_blocks=0); rt = d.runtime(a.device, c)
    rows,cmap,_ = d.load_data(a.kit_root); bound = d.binding(a.kit_root,c)
    fb = ck['binding']['feature_binding']
    d.require(fb['dataset_sha256'] == bound['dataset_sha256'] and
              fb['base_code_sha256'] == bound['code_sha256'] and ck['class_map'] == cmap, 'Data/base source mismatch')
    model = d.load_model(a.kit_root,c,a.device); s = ck['state_dict']
    probe = p.Probe(model.backbone,ck['recipe'],s['mean'],s['std'],s['theta']).to(a.device)
    probe.load_state_dict(s,strict=True)
    # Parent-batched replay changes the CUDA matrix shapes relative to feature
    # extraction. Use the same ordered crop batches before checking tight logits.
    loader=torch.utils.data.DataLoader(p.Crops(a.kit_root,rows['val']),batch_size=a.feature_batch,shuffle=False,num_workers=0)
    logits=[]
    with torch.inference_mode():
        for xs in loader:logits.append(probe(xs.to(a.device)).cpu())
    actual = d.metrics_from_logits(torch.cat(logits),rows['val'],cmap)
    expected = d.read_json(a.run/'candidates'/ck['candidate']['candidate']/'validation.json')
    d.require(actual['crop_ids']==expected['crop_ids'],'Crop order changed')
    delta = float((torch.tensor(actual['crop_logits'],dtype=torch.float64)-torch.tensor(expected['crop_logits'],dtype=torch.float64)).abs().max())
    d.require(delta < 1e-4, f'Logit mismatch {delta}')
    d.require(actual['confusion_matrix']==expected['confusion_matrix'],'Predictions changed')
    for key in actual['metrics']:
        d.require(abs(actual['metrics'][key]-expected['metrics'][key]) < 1e-6,'Metric mismatch '+key)
    report = dict(status='PASS',max_abs_logit_delta=delta,tolerance=1e-4,checkpoint_sha256=d.sha(path),
                  metrics=actual['metrics'],runtime=rt,feature_batch=a.feature_batch,test_evaluated=False,images_read=600,crops_read=680)
    d.write_json(a.run/'replay.json',report); print(json.dumps(report,indent=2))


if __name__=='__main__': main()
