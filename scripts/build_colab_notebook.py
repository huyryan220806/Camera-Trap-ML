"""Generate the editable Colab notebook using standard nbformat JSON."""
import ast
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=textwrap.dedent(s).strip().splitlines(keepends=True)))
def code(s):
    source=textwrap.dedent(s).strip()+'\n';ast.parse(source)
    cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=source.splitlines(keepends=True)))

md('''
# CameraTrapML — TV1 tự train DINOv3 trên Colab

**Đợt mới 18/11/2026.** Bắt đầu C01, sau đó thử từng thay đổi C02/C03 nếu cần.
4.246 ảnh train / 4.729 crop; 600 ảnh validation / 680 crop; không có Test.
Khởi tạo R0 đã kiểm định, DINOv3 ViT-S/16 + head 8 lớp. Không tiền huấn luyện từ đầu.

**Trước khi chạy:** upload ZIP và `.zip.sha256` vào **My Drive/CameraTrapML_Colab**.
Chọn **Python 3 → GPU L4** (T4 nếu không có), RAM cao cấp tắt, phiên bản mới nhất.
Đọc `README.md` trong gói. GPU/compute unit phụ thuộc Colab; không có cam kết đạt accuracy 88%.
''')
code('''
import sys, subprocess, os, json, hashlib, shutil, zipfile, signal
from pathlib import Path
import torch, torchvision
assert torch.cuda.is_available(), "Chọn Runtime → Change runtime type → GPU L4 hoặc T4 rồi kết nối lại."
assert tuple(map(int, torch.__version__.split('+')[0].split('.')[:2])) >= (2, 6), "Cần PyTorch >=2.6. Chọn runtime Colab mới."
print("Python:", sys.version)
print("PyTorch / torchvision:", torch.__version__, torchvision.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
print("BF16 supported:", torch.cuda.is_bf16_supported())
''')
md('''
## 1. Mount Drive và kiểm ZIP
Drive chỉ dùng lưu ZIP/checkpoint. Ảnh được giải nén vào `/content` để train.
Việc mount cần bạn đăng nhập và cấp quyền cho notebook. Chỉ sử dụng thư mục dự án bên dưới.
''')
code('''
from google.colab import drive
drive.mount('/content/drive')

DRIVE_HOME = Path('/content/drive/MyDrive/CameraTrapML_Colab')
ZIP_PATH = DRIVE_HOME / 'CameraTrapML_Colab_2026-11-18.zip'
SHA_PATH = ZIP_PATH.with_suffix('.zip.sha256')
KIT = Path('/content/CameraTrapML_Colab_Kit')
WORK = Path('/content/CameraTrapML_runs')
BACKUP = DRIVE_HOME / 'runs'

def file_sha(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()

assert ZIP_PATH.is_file() and SHA_PATH.is_file(), 'Upload cả ZIP và file .zip.sha256 vào DRIVE_HOME.'
expected_zip_sha = SHA_PATH.read_text().split()[0]
local_zip = Path('/content') / ZIP_PATH.name
if not local_zip.is_file() or file_sha(local_zip) != expected_zip_sha:
    print('Copy ZIP từ Drive vào /content ...')
    shutil.copy2(ZIP_PATH, local_zip)
assert file_sha(local_zip) == expected_zip_sha, 'ZIP sai SHA-256. Upload lại đúng file.'

with zipfile.ZipFile(local_zip) as z:
    manifest = json.loads(z.read('CameraTrapML_Colab_Kit/PACKAGE_CONTENTS.json'))
    names = z.namelist()
    assert len(names) == len(set(names)), 'Duplicate ZIP member'
    expected_names = {'CameraTrapML_Colab_Kit/' + n for n in manifest['files']}
    expected_names.add('CameraTrapML_Colab_Kit/PACKAGE_CONTENTS.json')
    assert set(names) == expected_names, 'ZIP inventory mismatch'
    for member in z.infolist():
        dest = (Path('/content') / member.filename).resolve()
        assert dest.is_relative_to(KIT), 'Unsafe archive path'
        assert not ((member.external_attr >> 16) & 0o170000) == 0o120000, 'Symlink rejected'
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_name(dest.name + '.extracting')
            with z.open(member) as src, temp.open('wb') as dst: shutil.copyfileobj(src, dst)
            os.replace(temp, dest)
        else:
            rel = dest.relative_to(KIT).as_posix()
            if rel in manifest['files'] and file_sha(dest) != manifest['files'][rel]['sha256']:
                raise RuntimeError('Local file differs; preserve it and use a fresh runtime: ' + rel)

for i, (name, meta) in enumerate(manifest['files'].items(), 1):
    path = (KIT / name).resolve()
    assert path.is_relative_to(KIT) and path.stat().st_size == meta['bytes'] and file_sha(path) == meta['sha256'], name
    if i % 1000 == 0: print('Verified payload files:', i)
print('PACKAGE PASS:', len(manifest['files']), 'files')
''')
md('''
## 2. Thư viện và lệnh chạy
Giữ nguyên cặp **torch/torchvision CUDA** Colab đang cung cấp. Các thư viện phụ chỉ được cài khi chưa thỏa yêu cầu. Runtime thực tế sẽ được ghi cùng checkpoint.
''')
code('''
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(KIT/'requirements-colab.txt')])

def run_command(command):
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1, start_new_session=True)
    try:
        for line in process.stdout: print(line, end='', flush=True)
        status = process.wait()
    except KeyboardInterrupt:
        os.killpg(process.pid, signal.SIGINT)
        try: process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL); process.wait()
        raise
    if status != 0: raise RuntimeError(f'Lệnh dừng với exit code {status}. Đọc lỗi phía trên; chưa chạy bước sau.')
''')
md('''
## 3. Chọn thí nghiệm và tham số
- **C01:** hai block cuối, dropout 0, weight decay 0,01. Chạy đầu tiên.
- **C02:** một block cuối, các tham số khác như C01.
- **C03:** hai block cuối + head dropout 0,1, các tham số khác như C01.

Mỗi lần thay config, dùng **RUN_ID mới** và RESUME=False. Đổi GPU/thư viện khi tiếp tục cần ALLOW_RUNTIME_CHANGE=True; không cam kết bit-for-bit. Không thay source/manifest/nhãn giữa run.
''')
code('''
EXPERIMENT = 'C01'  # C01 / C02 / C03
RESUME = False  # True khi tiếp tục đúng run đã có checkpoint
ALLOW_RUNTIME_CHANGE = False  # chỉ bật khi resume và chấp nhận ghi nhận runtime/GPU khác
SESSION_HOURS = 6  # giới hạn một phiên, epoch dở sẽ chạy lại khi resume

config = json.loads((KIT/'configs'/f'{EXPERIMENT}.json').read_text())
RUN_ID = config['run_id']  # đổi tên khi thử cấu hình mới, ví dụ COLAB_C04_lr_seed43
config['run_id'] = RUN_ID

# Sửa các dòng dưới CHỈ khi tạo run ID mới.
config['seed'] = 43
config['epochs'] = 20
config['patience'] = 5
config['backbone_lr'] = 1e-5
config['head_lr'] = 1e-4
config['weight_decay'] = 0.01
config['parent_batch'] = 16
config['crop_microbatch'] = 8
config['eval_batch'] = 16
config['workers'] = 2
config['precision'] = 'fp32'
# config['trainable_blocks'], config['head_dropout'] giữ theo preset C01/C02/C03.
# OOM: dùng run ID mới, thử crop_microbatch=4 và eval_batch=8 trước.

CONFIG_PATH = Path('/content') / f'{RUN_ID}.json'
CONFIG_PATH.write_text(json.dumps(config, indent=2))
def command(action):
    return [sys.executable, '-u', str(KIT/'colab_train.py'), action,
            '--kit-root', str(KIT), '--config', str(CONFIG_PATH),
            '--work-dir', str(WORK), '--backup-dir', str(BACKUP), '--device', 'cuda']
print(json.dumps(config, indent=2))
print('Backup:', BACKUP / RUN_ID)
''')
md('''
## 4. Preflight và smoke GPU
Kiểm đủ crop/hash/split trước. Smoke dùng vài ảnh train, kiểm cập nhật gradient, phần đóng băng và reload checkpoint. Nếu không PASS, dừng để xử lý lỗi. Chạy lại ô này khi đổi runtime.
''')
code('''
run_command(command('check'))
run_command(command('smoke'))
''')
md('''
## 5. Train hoặc tiếp tục
Chỉ chạy một notebook cho một run ID. Các đường train-eval và validation đo toàn bộ hai tập ở cuối epoch. Snapshot được lưu và kiểm SHA trên Drive sau mỗi epoch.

Nếu phiên Colab mất: kết nối lại, chạy ô 1–4 với cùng config, đặt RESUME=True, rồi chạy ô này. Epoch chưa hoàn tất sẽ chạy lại. Không sửa tổng epoch/LR/dropout giữa một run.
''')
code('''
cmd = command('train') + ['--session-hours', str(SESSION_HOURS)]
if RESUME: cmd.append('--resume')
if ALLOW_RUNTIME_CHANGE: cmd.append('--allow-runtime-change')
run_command(cmd)
''')
md('''
## 6. Xem biểu đồ và bảng metric
Loss online có augmentation; train eval và validation không augmentation, đều FP32. Accuracy/macro-F1 tính ở cấp ảnh. Không suy ra overfitting chỉ từ hai đường loss khác nhau.
''')
code('''
from IPython.display import display, Image as ShowImage
import pandas as pd
RUN_DIR = WORK / RUN_ID
for name in ('loss', 'accuracy', 'macro_f1'):
    path = RUN_DIR/'plots'/f'{name}.png'
    if path.exists(): display(ShowImage(filename=str(path)))
metrics_file = RUN_DIR/'metrics.csv'
if metrics_file.exists(): display(pd.read_csv(metrics_file).tail(20))
else: print('Chưa có epoch hoàn tất. Kiểm log và Drive snapshot.')
''')
md('''
## 7. Replay best checkpoint bằng tiến trình mới
Không train thêm. So crop ID, dự đoán và logits với best validation đã lưu. Nếu REVIEW_REQUIRED, xem khác biệt runtime và log trước khi dùng checkpoint cho demo. Chưa đánh giá Test.
''')
code('''
run_command(command('replay'))
''')
md('''
## 8. Xuất gói kết quả
Gói gồm best checkpoint + cấu hình + nguồn + runtime + biểu đồ, không đóng gói lại ảnh.
File resume đầy đủ vẫn nằm trong thư mục backup Drive, không chỉ trong ZIP kết quả này.
''')
code('''
from datetime import datetime, timezone
RUN_DIR = WORK / RUN_ID
assert (RUN_DIR/'best_model.pt').exists(), 'Chưa có best checkpoint. Train ít nhất một epoch rồi replay.'
replay_files = sorted(RUN_DIR.glob('replay_*.json'))
assert replay_files, 'Chạy ô Replay trước khi xuất kết quả.'
print('Replay:', json.loads(replay_files[-1].read_text())['status'])
stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
export = Path('/content') / f'{RUN_ID}_result_{stamp}.zip'
with zipfile.ZipFile(export, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
    paths = [RUN_DIR/'best_model.pt']
    for pattern in ('*.json', '*.csv', '*.md', '*.sha256', '*.py', '*.txt', 'plots/*.png'):
        paths.extend(RUN_DIR.glob(pattern))
    for path in sorted(set(paths)):
        if path.name != 'smoke.json': z.write(path, RUN_ID+'/'+path.relative_to(RUN_DIR).as_posix())
destination = DRIVE_HOME / 'results' / export.name
destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(export, destination)
assert file_sha(export) == file_sha(destination), 'Drive result copy checksum failed'
destination.with_suffix('.zip.sha256').write_text(file_sha(export)+'  '+export.name+'\\n')
print('Đã lưu:', destination)
print('SHA-256:', file_sha(export))
# Nếu muốn tải về máy ngay:
# from google.colab import files
# files.download(str(export))
''')
md('''
## Tiếp theo
Đọc C01 trước khi chọn C02/C03. Đổi một yếu tố mỗi lần, ghi lại cả run không cải thiện.
Sau khi chọn công thức, chạy thêm seed để xem ổn định. Test chỉ dùng sau khi khóa lựa chọn.

Nguồn: [SWG](https://lila.science/datasets/swg-camera-traps),
[Meta DINOv3](https://github.com/facebookresearch/dinov3),
[Colab FAQ](https://research.google.com/colaboratory/faq.html),
[PyTorch checkpoints](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).
''')

nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python',version='3.12'),colab=dict(name='CameraTrapML_Colab_Train.ipynb',provenance=[]),accelerator='GPU'),cells=cells)
for i,cell in enumerate(cells):cell['id']=f'colab-cell-{i:02}'
path=ROOT/'notebooks/CameraTrapML_Colab_Train.ipynb';path.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
print(path,len(cells),'cells; Python syntax PASS')
