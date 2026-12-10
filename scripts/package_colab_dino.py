"""Build a self-contained train/val-only Colab kit. Restartable crop export."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/handoffs/2026-11-18'
KIT = OUT / 'CameraTrapML_Colab_Kit'
R0 = ROOT / 'outputs/tv4/w5/intake_20261102/DINOv3_LP_run01/best_model.pt'
R0_SHA = 'acbe32252af4db420b7d6be4124b5273eadd81fff59620678d1f472413c0fbc3'
VENDOR = ROOT / 'outputs/tv4/w5/dinov3_architecture'
COMMIT = '6876159a11b4df116f30f667f8c9888617df0751'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def dump(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)

def rows(p): return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]

def sources():
    folders={k:ROOT/'data/processed'/k for k in ('comparison_v1','train_expansion_w6_v1')}
    expected={'comparison_v1':'d9fd5461e47be8b75cb214b988632405bcf3e629e258e35066115470b84b0a5f',
              'train_expansion_w6_v1':'a6ac6933062b51280ad66dbca07853005007cc8da09848adcbe84ed83be9dda5'}
    for k,f in folders.items():
        assert sha(f/'provenance.json')==expected[k],f'Provenance changed: {k}'
        p=json.loads((f/'provenance.json').read_text(encoding='utf-8'))
        for name,h in p['files_sha256'].items():
            target=(f/name).resolve()
            assert target.is_relative_to(f.resolve()) and sha(target)==h,name
    cmap=json.loads((folders['comparison_v1']/'class_map.json').read_text())
    train=rows(folders['train_expansion_w6_v1']/'b2/train.jsonl')
    val=rows(folders['comparison_v1']/'b2/val.jsonl')
    test=rows(folders['comparison_v1']/'b2/test.jsonl') # Metadata only; no test pixels exported.
    for a,b in ((train,val),(train,test),(val,test)):
        for field in ('image_id','seq_id','location'):
            assert not ({r[field] for r in a}&{r[field] for r in b}),f'Leakage: {field}'
        for field in ('sha256','pixel_sha256'):
            assert not ({r['quality'][field] for r in a}&{r['quality'][field] for r in b}),field
    assert len(train)==4729 and len(val)==680
    assert len({r['image_id'] for r in train})==4246 and len({r['image_id'] for r in val})==600
    for split,rs in (('train',train),('val',val)):
        counts=Counter(r['image_id'] for r in rs)
        assert len({r['crop_id'] for r in rs})==len(rs)
        for r in rs:
            assert r['split']==split and cmap[str(r['class_id'])]==r['label']
            assert r['parent_crop_count']==counts[r['image_id']]
            assert abs(r['sample_weight']-1/counts[r['image_id']])<1e-12
    return {'train':train,'val':val},cmap,expected

def prepare():
    data,cmap,origin=sources();KIT.mkdir(parents=True,exist_ok=True)
    identity={'source_provenance':origin,'crop_recipe':'PIL RGB -> frozen integer box -> lossless PNG; no resize or EXIF transpose'}
    bind=OUT/'crop_export_binding.json'
    if bind.exists(): assert json.loads(bind.read_text())==identity,'Export source changed'
    else: dump(bind,identity)
    progress=OUT/'crop_export_progress.jsonl'
    done={r['crop_id']:r for r in rows(progress)} if progress.exists() else {}
    completed={}
    for cid,r in done.items():
        if (KIT/r['path']).is_file() and sha(KIT/r['path'])==r['sha256']: completed[cid]=r
    groups=defaultdict(list)
    for rs in data.values():
        for r in rs: groups[r['image_id']].append(r)
    pending=[rs for rs in groups.values() if any(r['crop_id'] not in completed for r in rs)]
    print(f'Already verified {len(completed)}/5409 crops; remaining source images {len(pending)}',flush=True)
    def export(group):
        r=group[0];p=(ROOT/r['quality']['local_path']).resolve()
        assert p.is_relative_to((ROOT/'data/images').resolve()) and sha(p)==r['quality']['sha256'],r['image_id']
        result=[]
        with Image.open(p) as im:
            rgb=im.convert('RGB');assert rgb.size==(r['width'],r['height'])
            pixel=hashlib.sha256(f'RGB:{rgb.width}:{rgb.height}:'.encode()+rgb.tobytes()).hexdigest()
            assert pixel==r['quality']['pixel_sha256'],r['image_id']
            for r in group:
                if r['crop_id'] in completed: continue
                box=r['bbox_xyxy'];assert len(box)==4 and all(type(v) is int for v in box)
                assert 0<=box[0]<box[2]<=rgb.width and 0<=box[1]<box[3]<=rgb.height
                crop=rgb.crop(tuple(box))
                name='crops/'+r['split']+'/'+hashlib.sha256(r['crop_id'].encode()).hexdigest()+'.png'
                dest=KIT/name;dest.parent.mkdir(parents=True,exist_ok=True)
                temp=dest.with_suffix('.tmp');crop.save(temp,format='PNG',compress_level=3);temp.replace(dest)
                with Image.open(dest) as verify: assert verify.mode=='RGB' and verify.tobytes()==crop.tobytes()
                result.append({k:r[k] for k in ('crop_id','image_id','split','class_id','label','seq_id','location','parent_crop_count','sample_weight','bbox_xyxy')}|
                    {'path':name,'sha256':sha(dest),'crop_size':list(crop.size),
                     'source_sha256':r['quality']['sha256'],'source_pixel_sha256':pixel})
        return result
    with progress.open('a',encoding='utf-8') as log,ThreadPoolExecutor(max_workers=4) as pool:
        for n,new in enumerate(pool.map(export,pending),1):
            for row in new:
                log.write(json.dumps(row,ensure_ascii=False)+'\n');completed[row['crop_id']]=row
            log.flush()
            if n%100==0 or n==len(pending):print(f'Exported {len(completed)}/5409 crops',flush=True)
    assert len(completed)==5409
    counts={}
    for split,rs in data.items():
        records=[completed[r['crop_id']] for r in rs]
        dest=KIT/'data'/f'{split}.jsonl';dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in records),encoding='utf-8')
        parents={r['image_id']:r for r in records}
        counts[split]={'images':len(parents),'crops':len(records),'per_class_images':dict(Counter(r['class_id'] for r in parents.values())),
                       'sequences':len({r['seq_id'] for r in records}),'locations':len({r['location'] for r in records})}
    dump(KIT/'data/class_map.json',cmap)
    summary={**identity,'counts':counts,'test_images_included':False,'test_evaluated':False,
             'train_val_test_metadata_leakage_check':'PASS','files_sha256':{p.name:sha(p) for p in sorted((KIT/'data').glob('*')) if p.name!='dataset.json'},
             'images_source_bytes_verified':4846,'crop_rgb_roundtrip_verified':5409,
             'cropped_png_bytes':sum((KIT/r['path']).stat().st_size for r in completed.values())}
    dump(KIT/'data/dataset.json',summary)
    print(json.dumps(summary['counts']),flush=True)

def finish(stage_only=False):
    assert (KIT/'data/dataset.json').exists(),'Run --prepare-data first'
    assert sha(R0)==R0_SHA,'R0 changed'
    (KIT/'weights').mkdir(exist_ok=True);shutil.copy2(R0,KIT/'weights/R0_best.pt')
    assert subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()==COMMIT
    assert not subprocess.check_output(['git','-C',str(VENDOR),'status','--porcelain'],text=True).strip()
    files=subprocess.check_output(['git','-C',str(VENDOR),'ls-files'],text=True).splitlines()
    copied=[]
    for name in files:
        if name.startswith('dinov3/') and name.endswith('.py') or name in ('LICENSE','LICENSE.md','README.md','MODEL_CARD.md','hubconf.py'):
            p=KIT/'vendor/dinov3'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(VENDOR/name,p);copied.append(name)
    dump(KIT/'vendor/source.json',{'repository':'https://github.com/facebookresearch/dinov3','commit':COMMIT,
                                  'files_sha256':{n:sha(KIT/'vendor/dinov3'/n) for n in copied}})
    for source,target in [('src/training/colab_dino.py','colab_train.py'),('notebooks/CameraTrapML_Colab_Train.ipynb','CameraTrapML_Colab_Train.ipynb'),
                          ('docs/TRAIN_COLAB_20261118.md','README.md'),('requirements-colab.txt','requirements-colab.txt')]:
        shutil.copy2(ROOT/source,KIT/target)
    for p in (ROOT/'configs/colab').glob('*.json'):
        (KIT/'configs').mkdir(exist_ok=True);shutil.copy2(p,KIT/'configs'/p.name)
    if (OUT/'IMPLEMENTATION_QA.json').is_file():
        (KIT/'qa').mkdir(exist_ok=True)
        shutil.copy2(OUT/'IMPLEMENTATION_QA.json',KIT/'qa/IMPLEMENTATION_QA.json')
        shutil.copy2(OUT/'colab_tests.log',KIT/'qa/colab_tests.log')
    manifest={'schema':'CAMERATRAP_COLAB_KIT_V1','date':'2026-11-18','init_sha256':R0_SHA,'vendor_commit':COMMIT,
              'dataset_sha256':sha(KIT/'data/dataset.json'),'files':{p.relative_to(KIT).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size}
              for p in sorted(KIT.rglob('*')) if p.is_file() and p.name!='PACKAGE_CONTENTS.json' and '__pycache__' not in p.parts}}
    dump(KIT/'PACKAGE_CONTENTS.json',manifest)
    if stage_only:
        print('Staged code, data, checkpoint and pinned vendor; ZIP not yet created',flush=True)
        return
    archive=OUT/'CameraTrapML_Colab_2026-11-18.zip'
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            if json.loads(z.read('CameraTrapML_Colab_Kit/PACKAGE_CONTENTS.json'))==manifest:
                print('Archive already current',flush=True);return
        archive=OUT/'CameraTrapML_Colab_2026-11-18_v2.zip'
        if archive.exists(): raise FileExistsError('Keep existing v2; choose a new output version in builder')
    temp=archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for name in [*manifest['files'],'PACKAGE_CONTENTS.json']:
            p=KIT/name;z.write(p,'CameraTrapML_Colab_Kit/'+name,compress_type=zipfile.ZIP_STORED if p.suffix=='.png' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        for name,meta in manifest['files'].items():
            with z.open('CameraTrapML_Colab_Kit/'+name) as f:
                h=hashlib.file_digest(f,'sha256').hexdigest()
            assert h==meta['sha256'],name
    temp.replace(archive);h=sha(archive)
    archive.with_suffix('.zip.sha256').write_text(h+'  '+archive.name+'\n',encoding='ascii')
    dump(OUT/'PACKAGE_QA.json',{'status':'PASS','archive':str(archive),'bytes':archive.stat().st_size,'sha256':h,
         'files':len(manifest['files'])+1,'zip_crc_and_all_file_sha256_verified':True,'train_images':4246,'val_images':600,
         'train_crops':4729,'val_crops':680,'test_images':0,'training_performed_by_packager':False})
    print(str(archive),archive.stat().st_size,h,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-data',action='store_true');parser.add_argument('--stage-only',action='store_true');args=parser.parse_args()
    if args.prepare_data:prepare()
    else:finish(args.stage_only)
