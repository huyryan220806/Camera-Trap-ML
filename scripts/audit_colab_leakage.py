"""Read-only split/provenance audit plus train/val crop content and near-duplicate scan."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fft import dctn

ROOT=Path(__file__).resolve().parents[1]
KIT=ROOT/'outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit'
OUT=ROOT/'reports/colab/C04S_20261119';OUT.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rows(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines()]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
source={'train':rows(ROOT/'data/processed/train_expansion_w6_v1/b2/train.jsonl'),
        'val':rows(ROOT/'data/processed/comparison_v1/b2/val.jsonl'),
        'test':rows(ROOT/'data/processed/comparison_v1/b2/test.jsonl')}
portable={s:rows(KIT/f'data/{s}.jsonl') for s in ('train','val')}
provenance={}
for name in ('comparison_v1','train_expansion_w6_v1'):
    folder=ROOT/'data/processed'/name;index=read(folder/'provenance.json')
    for n,h in index['files_sha256'].items():assert sha(folder/n)==h,(name,n)
    provenance[name]=sha(folder/'provenance.json')
assert provenance==read(KIT/'data/dataset.json')['source_provenance']
checks={}
for a,b in itertools.combinations(source,2):
    result={}
    for key in ('image_id','seq_id','location','file_name','crop_id'):
        result[key]=len({r[key] for r in source[a]}&{r[key] for r in source[b]})
    for key in ('sha256','pixel_sha256'):
        result['source_'+key]=len({r['quality'][key] for r in source[a]}&{r['quality'][key] for r in source[b]})
    checks[a+'__'+b]=result
assert all(n==0 for result in checks.values() for n in result.values()),checks
for s in portable:
    assert len(portable[s])==len(source[s])
    for a,b in zip(portable[s],source[s]):
        for key in ('crop_id','image_id','seq_id','location','class_id','label','bbox_xyxy','parent_crop_count','sample_weight'):assert a[key]==b[key],key
        assert a['source_sha256']==b['quality']['sha256'] and a['source_pixel_sha256']==b['quality']['pixel_sha256']

r0_binding=read(ROOT/'reports/tv3/w5_final/DINOv3_LP_run01/binding.json')
assert sha(ROOT/'src/training/dino_probe.py')==r0_binding['code_sha256']
for n,h in r0_binding['data']['files'].items():assert sha(ROOT/'data/processed/comparison_v1'/n)==h,n
r0_rows=rows(ROOT/'data/processed/comparison_v1/b2/train.jsonl');r0_ids={r['image_id'] for r in r0_rows}
assert r0_ids<={r['image_id'] for r in source['train']}
assert not r0_ids&({r['image_id'] for r in source['val']}|{r['image_id'] for r in source['test']})

def bits(a):return int.from_bytes(np.packbits(np.asarray(a).ravel()).tobytes(),'big')
def phashes(im):
    gray=im.convert('L');a=np.asarray(gray.resize((32,32),Image.Resampling.LANCZOS),dtype=np.float64)
    v=dctn(a,type=2,norm='ortho')[:8,:8].ravel();p=v>np.median(v[1:]);p[0]=False
    h=np.asarray(gray.resize((9,8),Image.Resampling.LANCZOS),dtype=np.int16)
    v=np.asarray(gray.resize((8,9),Image.Resampling.LANCZOS),dtype=np.int16)
    return bits(p),bits(np.concatenate(((h[:,1:]>h[:,:-1]).ravel(),(v[1:]>v[:-1]).ravel())))
def inspect(r):
    path=KIT/r['path'];assert sha(path)==r['sha256'],r['crop_id']
    with Image.open(path) as im:
        im.load();assert im.mode=='RGB' and list(im.size)==r['crop_size']
        rgb=hashlib.sha256(f'RGB:{im.width}:{im.height}:'.encode()+im.tobytes()).hexdigest()
        ph,dh=phashes(im);small=np.asarray(im.resize((64,64)),dtype=np.float32)
        gray_proxy=float(np.mean(small.max(-1)-small.min(-1)))<2
        brightness=float(np.mean(np.asarray(im.convert('L').resize((64,64)))))
    return dict(crop_id=r['crop_id'],image_id=r['image_id'],split=r['split'],label=r['label'],
                width=r['crop_size'][0],height=r['crop_size'][1],pixel_sha256=rgb,phash64=f'{ph:016x}',
                dhash128=f'{dh:032x}',grayscale_proxy=gray_proxy,mean_brightness=brightness)
all_rows=portable['train']+portable['val'];features=[]
with ThreadPoolExecutor(max_workers=4) as pool:
    for i,result in enumerate(pool.map(inspect,all_rows),1):
        features.append(result)
        if i%1000==0:print(f'Crop content checked {i}/{len(all_rows)}',flush=True)
(OUT/'crop_quality_features.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in features),encoding='utf-8')
f={s:[r for r in features if r['split']==s] for s in ('train','val')}
cross_crop_png=len({r['sha256'] for r in portable['train']}&{r['sha256'] for r in portable['val']})
cross_crop_rgb=len({r['pixel_sha256'] for r in f['train']}&{r['pixel_sha256'] for r in f['val']})
def near_pairs(left,right):
    result=[];ref=[(r,int(r['phash64'],16),int(r.get('dhash128',r.get('dhash128','0')),16)) for r in right]
    for a in left:
        ph=int(a['phash64'],16);dh=int(a['dhash128'],16)
        for b,bp,bd in ref:
            dp=(ph^bp).bit_count()
            if dp<=4 and (dd:=(dh^bd).bit_count())<=6:
                result.append(dict(a_id=a.get('crop_id',a['image_id']),b_id=b.get('crop_id',b['image_id']),
                                   a_label=a['label'],b_label=b['label'],phash_distance=dp,dhash_distance=dd))
    return result
crop_near=near_pairs(f['train'],f['val']);write(OUT/'crop_near_duplicates.json',crop_near)
full=rows(ROOT/'data/processed/train_expansion_w6_v1/features.jsonl')
full_by_id={r['image_id']:r for r in full};full_sets={}
for s in source:
    ids={r['image_id']:r for r in source[s]}
    assert set(ids)<=set(full_by_id)
    for iid,r in ids.items():assert full_by_id[iid]['sha256']==r['quality']['sha256'] and full_by_id[iid]['pixel_sha256']==r['quality']['pixel_sha256']
    full_sets[s]=[full_by_id[iid] for iid in ids]
full_near={a+'__'+b:near_pairs(full_sets[a],full_sets[b]) for a,b in itertools.combinations(source,2)}
write(OUT/'source_near_duplicates_metadata.json',full_near)
pred=read(ROOT/'outputs/review_colab_C04S_20261119/intake/COLAB_C04S_dropout03_seed43/validation.json')['predictions']
per_parent={}
for r in f['val']:per_parent.setdefault(r['image_id'],[]).append(r)
groups={}
for name,predicate in [('any_crop_min_side_lt32',lambda rs:any(min(r['width'],r['height'])<32 for r in rs)),
                       ('all_crops_grayscale_proxy',lambda rs:all(r['grayscale_proxy'] for r in rs)),
                       ('any_color_crop_proxy',lambda rs:any(not r['grayscale_proxy'] for r in rs))]:
    subset=[p for p in pred if predicate(per_parent[p['image_id']])]
    groups[name]=dict(images=len(subset),errors=sum(p['true_class']!=p['predicted_class'] for p in subset))
quality={s:dict(crops=len(f[s]),min_side_lt32=sum(min(r['width'],r['height'])<32 for r in f[s]),
                grayscale_proxy_crops=sum(r['grayscale_proxy'] for r in f[s]),
                median_brightness=float(np.median([r['mean_brightness'] for r in f[s]]))) for s in f}
report=dict(status='NO_EXACT_CROSS_SPLIT_OVERLAP' if not cross_crop_png and not cross_crop_rgb else 'REVIEW_REQUIRED',
    cross_split_overlap=checks,crop_png_hash_overlap=cross_crop_png,crop_rgb_hash_overlap=cross_crop_rgb,
    crop_train_val_near_candidate_pairs=len(crop_near),source_near_candidate_pairs={k:len(v) for k,v in full_near.items()},
    near_rule='pHash64 distance<=4 AND dHash128 distance<=6; candidates only, visual review needed; not exhaustive',
    source_features_role='Verified historical hashes/features against current source manifests. No fresh Test pixel access.',
    source_provenance=provenance,all_portable_crop_files_rehashed_and_decoded=len(features),
    r0_train_images=len(r0_ids),r0_train_subset_of_current_train=True,r0_train_val_test_overlap=0,
    r0_source_sha256_matches_receipt=True,r0_training_source_review='train_head uses train_x and train labels for backward; val_x only in inference_mode for selection; no fitted dataset normalization',
    r0_feature_cache_shards_available_for_independent_recheck=False,
    limitations=['Cannot prove foundation-model pretraining did not include any SWG image.',
                'Historical test has been used earlier in this project; not a new untouched final benchmark.',
                'Validation reused for multiple model selections; avoid unbounded search on the same 600 images.',
                'Perceptual hash scan may miss near duplicates, and similar animals can be false positives.'],
    crop_quality=quality,c04s_validation_error_groups=groups,test_pixels_opened=False,test_evaluated=False,
    labels_changed=0,splits_changed=0)
write(OUT/'data_audit.json',report);print(json.dumps(report,indent=2))
