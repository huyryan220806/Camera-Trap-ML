"""Small standalone notebook update; reuses the user's already uploaded data ZIP."""
import ast
import hashlib
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]
nb=json.loads((ROOT/'notebooks/CameraTrapML_Colab_Train.ipynb').read_text(encoding='utf-8'))
cells=nb['cells']
def source(index,text):
    cells[index]['source']=(textwrap.dedent(text).strip()+'\n').splitlines(keepends=True)

presets={}
for name in ('C01','C02','C03'):
    c=json.loads((ROOT/f'configs/colab/{name}.json').read_text())
    c['run_id']=f'COLAB_{name}S_seed43'
    presets[name+'S']=c
    (ROOT/f'configs/colab/{name}S.json').write_text(json.dumps(c,indent=2)+'\n',encoding='utf-8')

source(0,'''
# CameraTrapML — lượt thử sau C01 (18/11/2026)

C01: **accuracy validation 86,50%, macro-F1 86,40%**, best epoch 15.
Train accuracy 94,09%: gap 7,59 điểm %. Validation loss đã phẳng, không phân kỳ.

Notebook này sửa lịch LR về 0 sớm một epoch và thử regularization có đối chứng.
**Không cần upload lại ZIP dữ liệu 3,60 GB.** Dùng ZIP + SHA cũ trên Drive.
Mã trainer mới đã nhúng trong notebook, được kiểm SHA và ghi vào thư mục riêng.
Không sửa kit cũ, không resume C01 bằng mã mới, không tiếp tục từ best C01.
Mọi lượt bên dưới đều khởi tạo cùng R0, giữ nguyên train/validation, không có Test.

**Thứ tự:** C01S → C03S; C02S nếu còn thời gian. Python 3, GPU L4 như C01.
Giữ FP32, batch và seed43 để so sánh. Mỗi run ID chỉ chạy trên một notebook tại một thời điểm.
''')
source(6,'''
## 3. Chọn lượt thử

| Preset | Block cuối được học | Head dropout | Mục đích |
|---|---:|---:|---|
| C01S | 2 | 0 | Đối chứng với lịch LR đã sửa |
| C03S | 2 | 0,1 | Thử thêm dropout, so với C01S |
| C02S | 1 | 0 | Thử giảm số tham số học, so với C01S |

Các cấu hình khác giống nhau: AdamW, weight decay 0,01; LR backbone 1e-5 / head 1e-4;
label smoothing 0; 20 epochs; warmup 2; patience 5; flip ngang 0,5.
`head_dropout=0.1` là bỏ ngẫu nhiên 10% phần tử đặc trưng trước lớp Linear khi train, tắt khi eval.

Chạy **C01S** trước; xuất ZIP kết quả. Sau đó đổi EXPERIMENT thành **C03S**, RESUME=False,
chạy lại từ ô cấu hình đến ô xuất kết quả. C02S là thử nghiệm bổ sung, không tự động chạy hàng loạt.
Nếu đổi bất kỳ thông số nào, dùng run ID mới. Không chọn mô hình chỉ vì hai đường loss gần nhau.
''')
config_code='PRESETS = '+repr(presets)+'\n'+textwrap.dedent('''
EXPERIMENT = 'C01S'  # C01S / C03S / C02S
RESUME = False  # True chỉ khi tiếp tục cùng run và cùng notebook phiên bản này
ALLOW_RUNTIME_CHANGE = False
SESSION_HOURS = 6

assert EXPERIMENT in PRESETS
config = dict(PRESETS[EXPERIMENT])

# Muốn tự thử tham số: bỏ comment dòng cần thay và đặt run_id mới.
# config['run_id'] = 'COLAB_C04S_custom_seed43'
# config['head_dropout'] = 0.1
# config['weight_decay'] = 0.01
# config['label_smoothing'] = 0.0
# config['backbone_lr'] = 1e-5
# config['head_lr'] = 1e-4
# config['trainable_blocks'] = 2

RUN_ID = config['run_id']
assert RUN_ID.startswith('COLAB_') and RUN_ID != 'COLAB_C01_seed43', 'Không ghi vào C01 cũ.'
CONFIG_PATH = Path('/content') / f'{RUN_ID}.json'
CONFIG_PATH.write_text(json.dumps(config, indent=2))
def command(action):
    return [sys.executable, '-u', str(TRAINER), action,
            '--kit-root', str(KIT), '--config', str(CONFIG_PATH),
            '--work-dir', str(WORK), '--backup-dir', str(BACKUP), '--device', 'cuda']
print(json.dumps(config, indent=2))
print('Trainer SHA:', file_sha(TRAINER))
print('Backup:', BACKUP / RUN_ID)
''')
source(7,config_code)
source(18,'''
## Đọc kết quả và quyết định

- So sánh **macro-F1 validation của best checkpoint**, accuracy, CE validation và recall từng lớp.
- C01S là đối chứng lịch LR mới; C01 cũ chỉ là mốc tham khảo (lịch LR khác).
- Giảm train accuracy nhưng validation không tăng chưa phải cải tiến; gap nhỏ do underfit cũng không tốt.
- C01 sai 81/600 ảnh. Muốn accuracy 88% cần đúng 528/600, hơn C01 9 ảnh.
  Chênh vài ảnh trên cùng validation chưa chứng minh khả năng tổng quát tốt hơn.
- Khi có ứng viên tốt, xác nhận thêm seed44/45 với run ID mới; giữ lại cả run kém.
- Không mở Test để chỉnh tham số; không sửa nhãn hoặc split nhằm tăng điểm.
- Checkpoint resume nằm trên Drive ở `runs/<RUN_ID>/`; ZIP kết quả nằm ở `results/`.
- `completion.json` cũ có thể ghi replay=PENDING; đọc receipt `replay_*.json` mới nhất sau ô Replay.

Nguồn: [PyTorch Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html),
[LambdaLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.LambdaLR.html).
''')
trainer=(ROOT/'src/training/colab_dino.py').read_bytes()
trainer_sha=hashlib.sha256(trainer).hexdigest()
install_code=f'TRAINER_SOURCE = {trainer.decode("utf-8")!r}\nEXPECTED_TRAINER_SHA = {trainer_sha!r}\n'+textwrap.dedent('''
assert hashlib.sha256(TRAINER_SOURCE.encode('utf-8')).hexdigest() == EXPECTED_TRAINER_SHA
PATCH_DIR = Path('/content/CameraTrapML_C01_Followup') / EXPECTED_TRAINER_SHA[:12]
PATCH_DIR.mkdir(parents=True, exist_ok=True)
TRAINER = PATCH_DIR/'colab_train.py'
payload = TRAINER_SOURCE.encode('utf-8')
if TRAINER.exists():
    assert TRAINER.read_bytes() == payload, 'Trainer khác nội dung; dùng runtime mới.'
else:
    temp = TRAINER.with_suffix('.tmp')
    temp.write_bytes(payload)
    os.replace(temp, TRAINER)
assert file_sha(TRAINER) == EXPECTED_TRAINER_SHA
print('TRAINER PATCH PASS:', TRAINER, EXPECTED_TRAINER_SHA)
''')
cells[6:6]=[
    dict(cell_type='markdown',metadata={},source=['## 2b. Cài bản sửa nhỏ đi kèm notebook\n','Giữ nguyên KIT đã kiểm SHA. Mã mới chạy ngoài thư mục KIT, chỉ dùng run ID mới.\n']),
    dict(cell_type='code',metadata={'collapsed':True},execution_count=None,outputs=[],source=install_code.splitlines(keepends=True))]
for i,cell in enumerate(cells):
    cell['id']=f'followup-{i:02}'
    if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
name='CameraTrapML_Colab_C01_Followup.ipynb'
nb['metadata']['colab']['name']=name
path=ROOT/'notebooks'/name
path.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
print(path, path.stat().st_size,'bytes;',len(cells),'cells; syntax PASS; trainer SHA',trainer_sha)
