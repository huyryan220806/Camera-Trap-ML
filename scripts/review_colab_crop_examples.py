"""Verify selected ambiguous crops against original pixels; no label edits."""
import hashlib
import json
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1]
KIT=ROOT/'outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit'
OUT=ROOT/'reports/colab/C04S_20261119'
source=[json.loads(x) for x in (ROOT/'data/processed/comparison_v1/b2/val.jsonl').read_text().splitlines()]
portable={x['crop_id']:x for x in [json.loads(x) for x in (KIT/'data/val.jsonl').read_text().splitlines()]}
prefixes=['ccd27735','c8233763','cc07d08e']
selected=[next(x for x in source if x['image_id'].startswith(prefix)) for prefix in prefixes]
fig,axes=plt.subplots(3,2,figsize=(12,12));receipts=[]
for row,axrow in zip(selected,axes):
    p=ROOT/row['quality']['local_path']
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==row['quality']['sha256']
    with Image.open(p) as im:
        original=im.convert('RGB');crop=original.crop(row['bbox_xyxy'])
        with Image.open(KIT/portable[row['crop_id']]['path']) as saved:
            assert crop.size==saved.size and crop.tobytes()==saved.tobytes()
        axrow[0].imshow(original);x0,y0,x1,y1=row['bbox_xyxy']
        axrow[0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='red',linewidth=2))
        axrow[1].imshow(crop)
    for ax in axrow:ax.axis('off')
    axrow[0].set_title('Original + locked box: '+row['image_id'][:8],fontsize=10)
    axrow[1].set_title('Exported crop: '+row['label']+' (unchanged)',fontsize=10)
    receipts.append(dict(image_id=row['image_id'],crop_id=row['crop_id'],label=row['label'],bbox_xyxy=row['bbox_xyxy'],
                         source_sha_pass=True,crop_rgb_byte_equality=True,labels_changed=False))
fig.suptitle('C04S ERROR REVIEW — original image and exact exported crop',fontsize=14)
fig.tight_layout(rect=(0,0,1,.96));fig.savefig(OUT/'source_crop_review.png',dpi=130);plt.close(fig)
(OUT/'source_crop_review.json').write_text(json.dumps(receipts,indent=2),encoding='utf-8')
print('3 ORIGINAL/CROP PIXEL PARITY CHECKS PASS')
