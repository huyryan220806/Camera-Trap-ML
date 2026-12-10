"""Ship C05A train-only photometric augmentation with an explicit epoch-zero audit."""
import ast
import hashlib
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]
nb=json.loads((ROOT/'notebooks/CameraTrapML_Colab_C04S_Dropout03.ipynb').read_text(encoding='utf-8'))
cells=nb['cells']
def put(cell,text):cell['source']=(textwrap.dedent(text).strip()+'\n').splitlines(keepends=True)
base=json.loads((ROOT/'configs/colab/C01S.json').read_text())
presets={'C05A':dict(base,run_id='COLAB_C05A_photo_seed43',augmentation='photometric_v1'),
         'C06A':dict(base,run_id='COLAB_C06A_photo_oneblock_seed43',augmentation='photometric_v1',trainable_blocks=1)}
for name,c in presets.items():(ROOT/f'configs/colab/{name}.json').write_text(json.dumps(c,indent=2)+'\n',encoding='utf-8')
put(cells[0],'''
# CameraTrapML — C05A: kiểm tra R0 và tăng biến thiên ảnh train (19/11/2026)

**C01S:** val accuracy86,50%, macro-F1 86,4116%; **C04S dropout0,3:** 86,17% / 86,0864%.
Dropout0,3 làm gap nhỏ hơn nhưng chưa làm validation tốt hơn. Không chạy lại C01S/C04S.

Lượt **C05A** trở về cấu hình C01S và thêm một recipe augmentation ảnh train:
brightness/contrast ±20%, saturation ±10%, xác suất chuyển xám10%. Giữ nguyên toàn bộ crop.
Không đổi split, nhãn, phép resize/normalize validation hoặc cách tính metric.

Notebook tự đo **epoch0 = R0 trước fine-tuning**, sau đó mới train; cả train và validation đều đo ở eval.
Mục tiêu là chất lượng validation và khả năng tổng quát, không ép hai đường trùng nhau.
**Đây là thí nghiệm chưa có kết quả, không có bảo đảm đạt88%.**

Dùng ZIP ảnh và SHA cũ trên Drive; không cần upload lại3,60GB. Chọn GPU L4, FP32.
Mã mới nhúng sẵn và lưu riêng. Không dùng notebook này resume C01S/C04S.
''')
selection=next(c for c in cells if c['cell_type']=='markdown' and ''.join(c['source']).startswith('## 3.'))
put(selection,'''
## 3. C05A — cấu hình mặc định

| Tham số | C05A |
|---|---|
| Augmentation train | ColorJitter(0,2;0,2;0,1;hue0) + RandomGrayscale(p0,1), vẫn flip0,5 |
| Head dropout / label smoothing | 0 / 0, giữ theo đối chứng tốt nhất C01S |
| Block học / LR backbone / LR head | 2 / 1e-5 / 1e-4 |
| Weight decay | 0,01 |
| Parent batch / microbatch / eval batch | 16 / 8 / 16 |
| Epoch / warmup / patience / seed | 20 / 2 / 5 / 43 |

Thay đổi có chủ đích so với C01S: **augmentation train**. Epoch0 là phép đo, không cập nhật trọng số.
Đã có test xác nhận tắt augmentation cho kết quả giống trainer C01S trên fixture CPU.
Không random crop/erase, không tự thay nhãn hoặc bỏ ảnh khó.

`C06A` chỉ là lựa chọn sau khi đọc C05A: cùng augmentation, chỉ học một block cuối.
Notebook không tự chạy C06A hay tìm kiếm hàng loạt. Chỉ bắt đầu C05A trong lượt này.
''')
cc=next(c for c in cells if ''.join(c['source']).startswith('PRESETS = '))
code='PRESETS = '+repr(presets)+'\n'+textwrap.dedent('''
EXPERIMENT = 'C05A'  # C06A chỉ thử sau khi đọc kết quả C05A
RESUME = False
ALLOW_RUNTIME_CHANGE = False
SESSION_HOURS = 6
assert EXPERIMENT in PRESETS
config = dict(PRESETS[EXPERIMENT])
# Nếu tự sửa tham số, dùng run_id mới; không sửa config trong lúc resume.
RUN_ID = config['run_id']
assert RUN_ID.startswith(('COLAB_C05','COLAB_C06')), 'Dùng run ID mới cho trainer augmentation.'
CONFIG_PATH = Path('/content') / f'{RUN_ID}.json'
CONFIG_PATH.write_text(json.dumps(config, indent=2))
def command(action):
    return [sys.executable, '-u', str(TRAINER), action,
            '--kit-root', str(KIT), '--config', str(CONFIG_PATH),
            '--work-dir', str(WORK), '--backup-dir', str(BACKUP), '--device', 'cuda']
print(json.dumps(config, indent=2)); print('Trainer SHA:', file_sha(TRAINER))
print('Backup:', BACKUP / RUN_ID)
''')
put(cc,code)
install=next(c for c in cells if ''.join(c['source']).startswith('TRAINER_SOURCE = '))
previous=''.join(install['source'])
tail=previous[previous.index("assert hashlib.sha256(TRAINER_SOURCE"):]
tail=tail.replace('/content/CameraTrapML_C01_Followup','/content/CameraTrapML_Augment')
trainer=(ROOT/'src/training/colab_dino_augment.py').read_bytes()
put(install,'TRAINER_SOURCE = '+repr(trainer.decode())+'\nEXPECTED_TRAINER_SHA = '+repr(hashlib.sha256(trainer).hexdigest())+'\n'+tail)

# The plotter retains raw values and marks the trained best epoch independently
# from epoch zero. The old plotter/notebooks stay untouched.
plot_source=(ROOT/'scripts/plot_colab_history.py').read_text(encoding='utf-8')
needle="    best=max(history,key=lambda r:r['validation']['macro_f1'])['epoch']"
assert plot_source.count(needle)==1
plot_source=plot_source.replace(needle,needle+'''
    initial_path=log_path.parent/'initial_metrics.json'
    initial_sha=None
    if initial_path.exists():
        initial_raw=initial_path.read_bytes();initial=json.loads(initial_raw)
        assert initial['epoch']==0
        initial_sha=hashlib.sha256(initial_raw).hexdigest()
        history=[initial]+history;epochs=[r['epoch'] for r in history]
''')
plot_source=plot_source.replace("smoothed=False,","smoothed=False,source_initial_metrics_sha256=initial_sha,")
plot_source=plot_source.replace("'Giá trị thật từng epoch, không làm mượt. Train/validation: eval, tắt dropout và augmentation.'",
    "('Epoch 0 = R0 trước fine-tuning. ' if initial_sha else '')+'Log thật; train/validation: eval, tắt dropout và augmentation.'")
ast.parse(plot_source)
(ROOT/'scripts/plot_colab_initial_history.py').write_text(plot_source,encoding='utf-8')
pc=next(c for c in cells if c['cell_type']=='code' and 'PLOTTER_SOURCE = ' in ''.join(c['source']))
old_code=''.join(pc['source'])
prefix=old_code[:old_code.index('# Biểu đồ ba ô')]
suffix=old_code[old_code.index("assert hashlib.sha256(PLOTTER_SOURCE"):]
put(pc,prefix+'\nPLOTTER_SOURCE = '+repr(plot_source)+'\nEXPECTED_PLOTTER_SHA = '+repr(hashlib.sha256(plot_source.encode()).hexdigest())+'\n'+suffix)
train_md=next(c for c in cells if c['cell_type']=='markdown' and ''.join(c['source']).startswith('## 5.'))
put(train_md,'''
## 5. Đo epoch0, train và lưu checkpoint

Đầu lượt mới, trainer đo toàn bộ train/validation với R0, không augmentation/dropout và không update.
Kết quả nằm trong `initial_metrics.json`, được giữ trong checkpoint resume.
Epoch0 chỉ là đối chứng; checkpoint tốt nhất vẫn chọn trong các epoch đã train bằng macro-F1 validation.

Sau đó mới chạy train. Nếu ngắt, dùng đúng notebook/config/run ID, RESUME=True và chạy lại các ô chuẩn bị.
Epoch dở chạy lại từ mốc đã hoàn tất. Không thay source/config giữa run.
''')
plot_md=next(c for c in cells if c['cell_type']=='markdown' and ''.join(c['source']).startswith('## 6.'))
put(plot_md,'''
## 6. Đọc biểu đồ và bảng số liệu

Hình ba ô bổ sung epoch0 từ phép đo thật để thấy R0 đã tốt đến đâu trước khi fine-tune.
Các biểu đồ riêng cũ vẫn bắt đầu từ epoch1. Không smoothing, không sửa hoặc kéo đường train xuống.
Train online objective có augmentation; train eval và validation đều tắt augmentation/dropout.
Hình zoom có nhãn, kèm hình đầy đủ từ0. Không xem gap nhỏ là bằng chứng duy nhất mô hình tốt.
''')
put(cells[-1],'''
## Tiêu chí kết thúc lượt này

1. Replay PASS, dữ liệu/nhãn/split không đổi; nguồn và config đúng C05A.
2. So best macro-F1/accuracy/CE validation với C01S (86,4116% / 86,50% / 0,420215).
3. Xem thay đổi so epoch0 R0; không tiếp tục tăng số epoch nếu validation đã chững.
4. Kiểm recall các lớp yếu và lỗi ảnh đơn sắc. Nếu train và validation cùng giảm, có thể đang underfit.
5. Nếu tốt hơn, xác nhận thêm seed trước kết luận. Nếu không cải thiện, đọc lỗi/dữ liệu trước lượt mới;
   C06A là tùy chọn một block, không tự động chạy. Không dùng Test để chỉnh thông số.

Kiểm train/val local không phát hiện giao nhau ID/chuỗi/địa điểm/hash crop hoặc cặp gần trùng theo ngưỡng quét.
Điều đó không chứng minh tuyệt đối không rò rỉ: dữ liệu pretraining của foundation model không kiểm hết,
validation đã dùng nhiều lần, Test lịch sử đã được xem trước trong dự án.

Nguồn: [ColorJitter](https://docs.pytorch.org/vision/main/generated/torchvision.transforms.v2.ColorJitter.html),
[Recognition in Terra Incognita](https://arxiv.org/abs/1807.04975).
''')
for i,c in enumerate(cells):
    c['id']=f'audit-augment-{i:02}'
    if c['cell_type']=='code':ast.parse(''.join(c['source']))
name='CameraTrapML_Colab_C05A_AuditAugment.ipynb'
nb['metadata']['colab']['name']=name
path=ROOT/'notebooks'/name;path.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
print(path,path.stat().st_size,'bytes; embedded trainer',hashlib.sha256(trainer).hexdigest())
