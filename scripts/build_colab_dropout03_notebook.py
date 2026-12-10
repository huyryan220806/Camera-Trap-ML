"""Create C04S as a config-only dropout ablation of audited C01S."""
import ast
import hashlib
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]
nb=json.loads((ROOT/'notebooks/CameraTrapML_Colab_C01_Followup.ipynb').read_text(encoding='utf-8'))
cells=nb['cells']
def set_source(cell,text):cell['source']=(textwrap.dedent(text).strip()+'\n').splitlines(keepends=True)

trainer=(ROOT/'src/training/colab_dino.py').read_bytes()
assert hashlib.sha256(trainer).hexdigest()=='a13ffba1187b8fefcc5628caa7be2d1b47f43025999844351ab43ecbdb725cf6', 'Keep trainer identical to C01S for this ablation'
base=json.loads((ROOT/'configs/colab/C01S.json').read_text())
config=dict(base,run_id='COLAB_C04S_dropout03_seed43',head_dropout=.3)
assert {k for k in base if base[k]!=config[k]}=={'run_id','head_dropout'}
(ROOT/'configs/colab/C04S.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
set_source(cells[0],'''
# CameraTrapML — C04S: thử head dropout 0,3 (19/11/2026)

Đối chứng **C01S đã xong**: validation accuracy **86,50%**, macro-F1 **86,4116%**, best epoch13.
Không cần chạy lại đối chứng. Lượt này chỉ đổi **head_dropout: 0 → 0,3**.

Mã trainer/scheduler, R0 khởi tạo, dữ liệu, seed, LR, batch, weight decay, smoothing đều giữ nguyên.
Dropout nằm trước head Linear, không phải đặt dropout=0,3 cho mọi block DINOv3.
Không resume từ C01S và không khởi tạo từ best C01S. Mỗi lượt bắt đầu cùng R0.

**Không cần upload lại ZIP ảnh 3,60 GB**; notebook nhúng trainer đã kiểm SHA.
Giữ ZIP + `.zip.sha256` cũ ở My Drive/CameraTrapML_Colab; chọn Python3, GPU L4, FP32.
Chạy các ô từ trên xuống với preset C04S có sẵn. Cuối run có hình ba ô Loss–Accuracy–Macro-F1.
''')
config_cell=next(c for c in cells if ''.join(c['source']).startswith('PRESETS = '))
text=''.join(config_cell['source'])
tree=ast.parse(text);presets=ast.literal_eval(tree.body[0].value)
presets['C04S']=config
text='PRESETS = '+repr(presets)+'\n'+text.split('\n',1)[1]
text=text.replace("EXPERIMENT = 'C01S'  # C01S / C03S / C02S","EXPERIMENT = 'C04S'  # mặc định dropout 0.3; C03S = 0.1 nếu cần so sánh sau")
text=text.replace("# config['run_id'] = 'COLAB_C04S_custom_seed43'","# config['run_id'] = 'COLAB_C05S_custom_seed43'")
text=text.replace("# config['head_dropout'] = 0.1","# config['head_dropout'] = 0.3")
set_source(config_cell,text)
select_md=next(c for c in cells if c['cell_type']=='markdown' and ''.join(c['source']).startswith('## 3.'))
set_source(select_md,'''
## 3. Cấu hình C04S — dropout 0,3

| Tham số | C01S đối chứng | C04S lượt này |
|---|---:|---:|
| Head dropout | 0 | **0,3** |
| Block cuối được học | 2 | 2 |
| LR backbone / head | 1e-5 / 1e-4 | Giữ nguyên |
| Weight decay | 0,01 | 0,01 |
| Label smoothing | 0 | 0 |
| Parent batch / crop microbatch | 16 / 8 | 16 / 8 |
| Epoch tối đa / patience | 20 / 5 | 20 / 5 |
| Seed / precision | 43 / FP32 | 43 / FP32 |

Run ID mới: **COLAB_C04S_dropout03_seed43**. Để RESUME=False khi bắt đầu.
Không tăng batch, LR hoặc số block trong lượt này; cần tách tác động của dropout.
Sau ngắt phiên, cùng notebook/config/run ID và RESUME=True để tiếp tục checkpoint epoch đã hoàn tất.
''')
plot_cell=next(c for c in cells if c['cell_type']=='code' and 'metrics_file = RUN_DIR' in ''.join(c['source']))
plot_source=(ROOT/'scripts/plot_colab_history.py').read_text(encoding='utf-8')
extra='\n# Biểu đồ ba ô, tách khỏi trainer để giữ nguyên source hash C01S.\n'
extra+='PLOTTER_SOURCE = '+repr(plot_source)+'\n'
extra+='EXPECTED_PLOTTER_SHA = '+repr(hashlib.sha256(plot_source.encode()).hexdigest())+'\n'
extra+=textwrap.dedent('''
assert hashlib.sha256(PLOTTER_SOURCE.encode('utf-8')).hexdigest() == EXPECTED_PLOTTER_SHA
plot_namespace = {'__name__': 'colab_history_plotter'}
exec(compile(PLOTTER_SOURCE, 'colab_history_plotter', 'exec'), plot_namespace)
if (RUN_DIR/'train_log.json').exists():
    combined_paths = plot_namespace['render_history_file'](RUN_DIR/'train_log.json', RUN_DIR/'plots', RUN_ID)
    for path in combined_paths: display(ShowImage(filename=str(path)))
    shutil.copy2(RUN_DIR/'plots/training_history_provenance.json', RUN_DIR/'training_history_provenance.json')
    (RUN_DIR/'plot_history.py').write_text(PLOTTER_SOURCE, encoding='utf-8')
''')
set_source(plot_cell,''.join(plot_cell['source'])+extra)
plot_md=next(c for c in cells if c['cell_type']=='markdown' and ''.join(c['source']).startswith('## 6.'))
set_source(plot_md,'''
## 6. Xem loss, accuracy, macro-F1 và hình ba ô

Train eval và validation đều đo cuối epoch, FP32, tắt augmentation và dropout.
Train online objective có flip/dropout và trọng số thay đổi trong epoch nên có thể khác train eval loss.
Head dropout 0,3 chỉ tác động khi học; không có nghĩa đường train eval tự giảm 30%.

Biểu đồ ba ô dùng đúng điểm trong log, không làm mượt hoặc kéo hai đường sát nhau.
Có bản trục Y phóng to (ghi rõ) và bản đầy đủ từ 0. Các biểu đồ riêng cũ vẫn được giữ.
''')
set_source(cells[-1],'''
## Đánh giá C04S sau khi xong

- So best checkpoint với C01S: macro-F1 **86,4116%**, accuracy **86,50%**, CE **0,420215**.
- Gap accuracy C01S ở best epoch13: **7,54 điểm %**. Gap nhỏ hơn chỉ có ích khi validation vẫn tốt hoặc cải thiện.
- Nếu train giảm và validation cũng giảm: dropout 0,3 có thể quá mạnh. Có thể thử C03S dropout0,1; không kết luận trước kết quả.
- Kiểm recall mang lớn và masked_palm_civet. Không thay nhãn/split để tăng điểm.
- Chọn checkpoint bằng macro-F1 validation; chỉ mở Test sau khi khóa lựa chọn.
- Chạy Replay rồi Export. ZIP chứa checkpoint, config, log và cả hình ba ô; file resume vẫn ở Drive/runs/<RUN_ID>/.
- Biểu đồ của bài khác phụ thuộc dataset, cách split, khởi tạo và định nghĩa F1; hình hai đường gần nhau không phải tiêu chuẩn bắt buộc.

Nguồn: [PyTorch Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html).
''')
for i,c in enumerate(cells):
    c['id']=f'dropout03-{i:02}'
    if c['cell_type']=='code':ast.parse(''.join(c['source']))
name='CameraTrapML_Colab_C04S_Dropout03.ipynb'
nb['metadata']['colab']['name']=name
path=ROOT/'notebooks'/name
path.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
print(path,path.stat().st_size,'bytes;',len(cells),'cells; syntax PASS')
