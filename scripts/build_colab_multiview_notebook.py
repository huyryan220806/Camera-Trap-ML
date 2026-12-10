"""Build a Colab reproduction notebook for fixed C05A four-view inference."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import textwrap
ROOT=Path(__file__).resolve().parents[1]
old=json.loads((ROOT/'notebooks/CameraTrapML_Colab_C05A_AuditAugment.ipynb').read_text(encoding='utf8'))
cells=[]
def add(kind,text):
    c=dict(cell_type=kind,metadata={},source=(textwrap.dedent(text).strip()+'\n').splitlines(keepends=True))
    if kind=='code':c.update(outputs=[],execution_count=None);ast.parse(''.join(c['source']))
    cells.append(c)
add('markdown','''
# CameraTrapML — C07TTA: cải thiện suy luận từ checkpoint C05A

Kết quả kiểm tra local trên 600 ảnh validation: **C05A 86,67% → bốn view 87,83% accuracy**,
macro-F1 **86,57% → 87,81%**, CE **0,42068 → 0,40475**. Đây là validation, chưa chứng minh trên một test mới.

Giữ nguyên trọng số C05A. Dự đoán bốn lần: 256px gốc/lật ngang và 384px gốc/lật ngang.
Trung bình đều softmax score theo crop, rồi theo ảnh. Không chọn view dựa trên nhãn đúng.
Chi phí khoảng bốn lần suy luận; không gọi softmax score là xác suất đã hiệu chỉnh.

**Không train lại trong notebook này.** Không có loss curve huấn luyện mới; metric/biểu đồ của C05A cũ giữ nguyên.
Đây là phép tái lập kết quả trước khi kết nối vào demo, chưa tự đổi adapter ứng dụng.
Kết quả dựa trên crop GT, không phải độ chính xác toàn hệ thống detector + classifier.

Dùng GPU L4/T4, kit ảnh cũ trên Drive và ZIP kết quả C05A đã có. Không cần tải lại ảnh SWG.
''')
cells.extend(copy.deepcopy(old['cells'][1:6]))
add('markdown','''
## 3. Nạp source và checkpoint đã kiểm định

ZIP C05A phải ở `MyDrive/CameraTrapML_Colab/results/` với đúng tên bên dưới.
Code/checkpoint có SHA cố định; kết quả lưu trực tiếp lên Drive để tiếp tục được sau gián đoạn.
''')
sources={'colab_base.py':(ROOT/'src/training/colab_dino_augment.py').read_text(encoding='utf8'),
         'colab_multiview.py':(ROOT/'src/training/colab_dino_multiview.py').read_text(encoding='utf8'),
         'predict_colab_multiview.py':(ROOT/'scripts/predict_colab_multiview.py').read_text(encoding='utf8')}
hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()}
add('code','SOURCES = '+repr(sources)+'\nEXPECTED_SHA = '+repr(hashes)+'\n'+textwrap.dedent('''
SOURCE_DIR = Path('/content/C07TTA')/EXPECTED_SHA['colab_multiview.py'][:12]
SOURCE_DIR.mkdir(parents=True,exist_ok=True)
RUN_NAME = 'COLAB_C07TTA_C05A_fourview_v1'
RUN_DIR = DRIVE_HOME/'runs'/RUN_NAME
RUN_DIR.mkdir(parents=True,exist_ok=True)
for name,source in SOURCES.items():
    raw=source.encode(); assert hashlib.sha256(raw).hexdigest()==EXPECTED_SHA[name]
    (SOURCE_DIR/name).write_bytes(raw)
    dst=RUN_DIR/name
    if dst.exists():assert file_sha(dst)==EXPECTED_SHA[name], 'Source đổi; dùng run name mới.'
    else:dst.write_bytes(raw)
C05_ZIP = DRIVE_HOME/'results/COLAB_C05A_photo_seed43_result_20261119T081815.zip'
assert C05_ZIP.is_file(), 'Upload ZIP kết quả C05A vào Drive/results (không phải ZIP ảnh).'
assert file_sha(C05_ZIP)=='590a3afc453b2f252ad43c86b5652cf8c448e21a175cfff5e83b4283359080eb'
CHECKPOINT = RUN_DIR/'C05A_best_model.pt'
REFERENCE = RUN_DIR/'C05A_reference_validation.json'
with zipfile.ZipFile(C05_ZIP) as z:
    for member,target in [('best_model.pt',CHECKPOINT),('validation.json',REFERENCE)]:
        data=z.read('COLAB_C05A_photo_seed43/'+member)
        if target.exists():assert file_sha(target)==hashlib.sha256(data).hexdigest()
        else:target.write_bytes(data)
assert file_sha(CHECKPOINT)=='041ea0c96d77f26544b11c515370bdb3496f928eb7c2d5f9add61e1e9e1e5351'
COMMAND=[sys.executable,'-u',str(SOURCE_DIR/'colab_multiview.py'),'--kit-root',str(KIT),
         '--checkpoint',str(CHECKPOINT),'--reference',str(REFERENCE),'--out',str(RUN_DIR),'--device','cuda']
print('Run:',RUN_DIR)
'''))
add('markdown','''
## 4. Chạy bốn view cố định

Mỗi view hoàn tất có hash receipt và được tái dùng khi chạy lại.
Nếu ngắt giữa một view, view đó chạy lại. Giữ nguyên code/runtime/run name khi tiếp tục.

Baseline được đối chiếu với C05A gốc: toàn bộ dự đoán và metric phải khớp. Nếu logits khác quá 1e-4
giữa các phiên bản PyTorch/GPU nhưng dự đoán/metric khớp, báo cáo ghi rõ `FLOAT_DRIFT_ABOVE_1e-4`.
Điều đó không được gọi là strict logit replay PASS. Bước sau kiểm riêng việc tái lập trong cùng runtime.
''')
add('code','run_command(COMMAND)')
add('markdown','''
## 5. Xem số liệu

`four_view_primary` là cấu hình chính định trước. `flip_256` và `scale_384` là đối chứng,
không tự chọn một kiểu xử lý riêng cho từng ảnh theo nhãn đúng. 88% trên 600 ảnh cần 528 ảnh đúng;
527/600 là 87,83%, không ghi thành đã đạt 88%.
''')
add('code','''
import pandas as pd
from IPython.display import display
summary=json.loads((RUN_DIR/'summary.json').read_text())
table=[]
for name,result in summary['results'].items():
    m=result['metrics']
    table.append(dict(method=name,accuracy=100*m['accuracy'],macro_f1=100*m['macro_f1'],
                      loss=m['image_balanced_crop_ce'],fixed=result['fixed'],new_errors=result['regressions'],
                      seconds=result['seconds_decode_transform_inference']))
display(pd.DataFrame(table))
print('Baseline strict logit check:',summary['baseline_strict_logit_check'])
print('Primary:',summary['primary'])
''')
add('markdown','''
## 6. Replay bằng tiến trình mới, đọc lại ảnh của cả bốn view

Lần này không lấy cache logits để suy luận. So sánh từng view trong cùng runtime ở ngưỡng 1e-5,
kiểm dự đoán và metric tổng hợp. Chỉ xuất gói bàn giao khi bước này PASS.
''')
add('code',"run_command(COMMAND+['--replay'])\nreceipt=json.loads((RUN_DIR/'replay.json').read_text())\nassert receipt['status']=='PASS'\nprint(receipt)")
add('markdown','''
## 7. Xuất kết quả

Gói có checkpoint C05A, cấu hình bốn view, source, metric từng view và replay. Chỉ nạp weights C05A
bằng cách cũ sẽ vẫn là baseline; muốn dùng C07TTA phải giữ đủ quy trình trung bình bốn view.
''')
add('code','''
from datetime import datetime,timezone
assert json.loads((RUN_DIR/'replay.json').read_text())['status']=='PASS'
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
RESULTS=DRIVE_HOME/'results';RESULTS.mkdir(parents=True,exist_ok=True)
archive=RESULTS/f'{RUN_NAME}_result_{stamp}.zip';local=Path('/content')/archive.name
with zipfile.ZipFile(local,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in sorted(RUN_DIR.rglob('*')):
        if f.is_file() and '__pycache__' not in f.parts and not f.name.endswith('.tmp'):
            z.write(f,f'{RUN_NAME}/{f.relative_to(RUN_DIR).as_posix()}')
digest=file_sha(local);shutil.copy2(local,archive);assert file_sha(archive)==digest
archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\\n')
print('Gửi ZIP và SHA:',archive,archive.with_suffix('.zip.sha256'),sep='\\n')
''')
add('markdown','''
## 8. Thử ảnh của bạn (tùy chọn)

Tải một ảnh đã cắt quanh con vật vào mục Files của Colab và điền đường dẫn vào `CROP_PATHS`.
Ví dụ một ảnh là `['/content/anh_con_vat.jpg']`. Chương trình trả ba loài có điểm cao nhất trong tám lớp đã học.
Nếu gộp nhiều crop, hãy dùng các crop cùng loài trong cùng một ảnh như quy ước đánh giá.
''')
add('code','''
CROP_PATHS = []
if CROP_PATHS:
    run_command([sys.executable, str(SOURCE_DIR/'predict_colab_multiview.py'),
                 '--kit-root', str(KIT), '--checkpoint', str(CHECKPOINT), '--crop', *CROP_PATHS])
''')
for i,c in enumerate(cells):
    c['id']=f'c07tta-{i:02d}'
    if c['cell_type']=='code':ast.parse(''.join(c['source']));c['outputs']=[];c['execution_count']=None
name='CameraTrapML_Colab_C07TTA_FourView.ipynb'
nb=dict(nbformat=4,nbformat_minor=5,metadata=copy.deepcopy(old['metadata']),cells=cells)
nb['metadata']['colab']['name']=name
out=ROOT/'notebooks'/name;out.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf8')
print(out,hashlib.sha256(out.read_bytes()).hexdigest())
