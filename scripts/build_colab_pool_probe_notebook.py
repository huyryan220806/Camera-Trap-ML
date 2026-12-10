"""Portable C07P notebook; reuse the original verified 3.6 GB data kit."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]
old=json.loads((ROOT/'notebooks/CameraTrapML_Colab_C05A_AuditAugment.ipynb').read_text(encoding='utf-8'))
cells=[]
def cell(kind, source):
    c=dict(cell_type=kind,metadata={},source=(textwrap.dedent(source).strip()+'\n').splitlines(keepends=True))
    if kind=='code': c.update(execution_count=None,outputs=[]);ast.parse(''.join(c['source']))
    cells.append(c)

cell('markdown','''
# CameraTrapML — C07P: CLS + mean patch, backbone đóng băng

C06A: val accuracy **85,67%**, macro-F1 **85,59%**; C05A: **86,67% / 86,57%**.
Giảm số block học chưa cải thiện. Thí nghiệm này kiểm tra **biểu diễn đặc trưng và regularization của head**.

- Giữ 4.246 ảnh train / 600 validation; không có Test. Chọn R0 hoặc checkpoint C05A đã kiểm định.
- Trích feature một lần: CLS (384 chiều) và CLS + mean patch (768 chiều).
- Đóng băng toàn bộ backbone. Chuẩn hóa chỉ fit từ train, mỗi ảnh tổng trọng số 1.
- Sáu cấu hình cố định sau pilot: 2 biểu diễn × L2 lambda {0,01; 0,1; 1}.
- Fit head bằng L-BFGS; dừng theo objective/gradient **train**, không early-stop theo validation.
- Chọn trong các **final fit đã hội tụ** bằng macro-F1 validation. Xuất đầy đủ cả sáu kết quả.

**Không phải fine-tuning C05A/C06A. Biểu đồ là vòng lặp L-BFGS, không phải epoch; không làm mượt.**
Không có bảo đảm đạt 88% hoặc hai đường train/val trùng nhau. Head mới cần loader riêng trong notebook.

GPU L4/T4 dùng để trích feature và replay. Fit head sử dụng CPU từ cache nên GPU thấp ở bước này là bình thường.
Kit ZIP/SHA cũ trên Drive vẫn dùng được, không upload lại ảnh.

Nguồn: [Model card DINOv3](https://github.com/facebookresearch/dinov3/blob/main/MODEL_CARD.md).
''')
cells.extend(copy.deepcopy(old['cells'][1:6]))
# Extra libraries for the deterministic convex head optimizer.
cells[-1]['source'].insert(1,"subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'scipy>=1.11', 'threadpoolctl>=3.1', 'matplotlib>=3.7'])\n")
cell('markdown','''
## 3. Cài source và chọn thư mục run

Code nhúng được kiểm SHA. Cache feature và candidate hoàn tất được lưu trực tiếp trong thư mục run trên Drive.
Chạy lại cùng notebook/cấu hình/runtime sẽ kiểm hash và bỏ qua phần hoàn tất.
Nếu ngắt giữa một lần fit head, head đó chạy lại từ đầu; các head đã hoàn tất giữ nguyên.
Không đổi runtime/thư viện/config giữa run. Nếu cần đổi, dùng tên run mới.
''')
sources={
    'colab_base.py':(ROOT/'src/training/colab_dino_augment.py').read_text(encoding='utf-8'),
    'colab_probe.py':(ROOT/'src/training/colab_dino_pool_probe.py').read_text(encoding='utf-8'),
    'replay_probe.py':(ROOT/'scripts/replay_colab_pool_probe.py').read_text(encoding='utf-8'),
}
hashes={name:hashlib.sha256(s.encode()).hexdigest() for name,s in sources.items()}
install='SOURCES = '+repr(sources)+'\nEXPECTED_SHA = '+repr(hashes)+'\n'+textwrap.dedent('''
SOURCE_DIR = Path('/content/CameraTrapML_C07P') / EXPECTED_SHA['colab_probe.py'][:12]
SOURCE_DIR.mkdir(parents=True, exist_ok=True)
for name, source in SOURCES.items():
    raw = source.encode('utf-8')
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_SHA[name]
    (SOURCE_DIR / name).write_bytes(raw)
BACKBONE = 'C05A'  # 'R0' dùng checkpoint trong kit; C05A dùng ZIP kết quả cũ trên Drive.
assert BACKBONE in ('R0','C05A')
RUN_NAME = f'COLAB_C07P_{BACKBONE}_pool_probe_v2'
RUN_DIR = DRIVE_HOME / 'runs' / RUN_NAME
RUN_DIR.mkdir(parents=True, exist_ok=True)
for name in SOURCES:
    dst = RUN_DIR / name
    if dst.exists(): assert file_sha(dst) == EXPECTED_SHA[name], 'Source đã thay đổi; dùng tên run mới.'
    else: shutil.copy2(SOURCE_DIR / name, dst)
COMMAND = [sys.executable, '-u', str(SOURCE_DIR/'colab_probe.py'), '--kit-root', str(KIT),
           '--out', str(RUN_DIR), '--device', 'cuda', '--batch', '32', '--workers', '0', '--maxiter', '1000']
if BACKBONE == 'C05A':
    C05_ZIP = DRIVE_HOME/'results/COLAB_C05A_photo_seed43_result_20261119T081815.zip'
    assert C05_ZIP.is_file(), 'Thiếu ZIP C05A trong Drive/results; upload ZIP kết quả C05A hoặc đổi BACKBONE=R0.'
    assert file_sha(C05_ZIP) == '590a3afc453b2f252ad43c86b5652cf8c448e21a175cfff5e83b4283359080eb', 'ZIP C05A sai SHA'
    checkpoint = SOURCE_DIR/'C05A_best_model.pt'
    with zipfile.ZipFile(C05_ZIP) as z:
        with z.open('COLAB_C05A_photo_seed43/best_model.pt') as src, checkpoint.open('wb') as dst:
            shutil.copyfileobj(src,dst)
    assert file_sha(checkpoint) == '041ea0c96d77f26544b11c515370bdb3496f928eb7c2d5f9add61e1e9e1e5351'
    COMMAND += ['--backbone-checkpoint',str(checkpoint)]
print('Run:', RUN_DIR)
print('Giữ nguyên lệnh này khi chạy tiếp sau gián đoạn.')
''')
cell('code',install)
cell('markdown','''
## 4. Trích đặc trưng và fit sáu head

Chạy một lần. Có log tiến độ từng 256 crop, rồi mỗi 10 vòng lặp L-BFGS.
Backbone không cập nhật. Scaler và gradient chỉ dùng train; validation chỉ để báo cáo và chọn final candidate.
Không sửa lambda dựa trên đường cong để ép hai đường trùng nhau.

Nếu gián đoạn: mở lại đúng notebook, chạy các cell chuẩn bị và cell này. Không cần đặt RESUME.
Cache/candidate chỉ được tái sử dụng khi binding và SHA khớp; có lỗi hash thì dừng để điều tra.
''')
cell('code',"run_command(COMMAND)")
cell('markdown','''
## 5. Kết quả thật và biểu đồ

`optimizer.success=False` nghĩa là chưa đạt tiêu chí dừng của L-BFGS; candidate đó không được chọn.
So với C05A 86,67% accuracy / 86,57% macro-F1. Một chênh lệch nhỏ trên validation chưa chứng minh tổng quát tốt hơn.
Biểu đồ bắt đầu từ head bằng 0; không so iteration 0 này với R0/C05A đã huấn luyện head.
''')
cell('code','''
from IPython.display import display, Image as ShowImage
import pandas as pd
summary = json.loads((RUN_DIR/'summary.json').read_text())
assert summary['complete']
table = []
for item in summary['candidates']:
    table.append(dict(candidate=item['candidate'], train_acc=100*item['train']['accuracy'],
                      val_acc=100*item['validation']['accuracy'], val_macro_f1=100*item['validation']['macro_f1'],
                      val_ce=item['validation']['image_balanced_crop_ce'], converged=item['optimizer']['success']))
display(pd.DataFrame(table))
chosen = summary['selected']['candidate']
print('Selected:', chosen)
display(ShowImage(filename=str(RUN_DIR/'candidates'/chosen/'training_history.png')))
print('Đây là số liệu vừa chạy trên runtime này. Không dùng ảnh mô phỏng hoặc đường đã làm mượt.')
''')
cell('markdown','''
## 6. Nạp lại checkpoint và suy luận 600 ảnh validation

Tiến trình mới nạp `CAMERATRAP_DINO_POOL_PROBE_V1`, đọc lại ảnh và đối chiếu logits/nhãn/metric.
Không lấy cache feature làm bằng chứng duy nhất về khả năng nạp mô hình.
Checkpoint này có kiến trúc head khác C05A; dùng `Probe`/script replay đi kèm, không nạp bằng adapter cũ.
''')
cell('code','''
run_command([sys.executable, '-u', str(SOURCE_DIR/'replay_probe.py'), '--kit-root', str(KIT),
             '--run', str(RUN_DIR), '--device', 'cuda'])
receipt = json.loads((RUN_DIR/'replay.json').read_text())
assert receipt['status'] == 'PASS'
print(receipt)
''')
cell('markdown','''
## 7. Xuất gói kết quả để kiểm tra

Gồm checkpoint, source, binding/runtime, sáu candidate, biểu đồ và replay; không đóng gói lại ảnh hoặc cache feature.
Cache vẫn ở `Drive/CameraTrapML_Colab/runs/<RUN_NAME>/features` để tiếp tục khi cần.
''')
cell('code','''
from datetime import datetime, timezone
assert json.loads((RUN_DIR/'replay.json').read_text())['status'] == 'PASS'
assert json.loads((RUN_DIR/'summary.json').read_text())['complete']
stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
results = DRIVE_HOME/'results'; results.mkdir(parents=True, exist_ok=True)
archive = results/f'{RUN_NAME}_result_{stamp}.zip'
local_archive = Path('/content')/archive.name
with zipfile.ZipFile(local_archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for file in sorted(RUN_DIR.rglob('*')):
        rel = file.relative_to(RUN_DIR)
        if file.is_file() and 'features' not in rel.parts and '__pycache__' not in rel.parts and not file.name.endswith('.tmp'):
            z.write(file, f'{RUN_NAME}/{rel.as_posix()}')
digest = file_sha(local_archive)
shutil.copy2(local_archive, archive); assert file_sha(archive) == digest
archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\\n')
print('Gửi 2 file này:', archive, archive.with_suffix('.zip.sha256'), sep='\\n')
''')
for i,c in enumerate(cells):
    c['id']=f'c07p-{i:02d}'
    if c['cell_type']=='code':
        ast.parse(''.join(c['source']));c['outputs']=[];c['execution_count']=None
name='CameraTrapML_Colab_C07P_PooledProbe.ipynb'
nb=dict(nbformat=4,nbformat_minor=5,metadata=copy.deepcopy(old['metadata']),cells=cells)
nb['metadata']['colab']['name']=name
path=ROOT/'notebooks'/name;path.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
print(path,hashlib.sha256(path.read_bytes()).hexdigest(),len(cells),'cells')
