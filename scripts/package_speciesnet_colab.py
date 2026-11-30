"""Build the SWG Colab sessions from the exact C24 crops and official Google model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "outputs/handoffs/2026-11-29/SpeciesNet_SWG_Colab"
PACK = ROOT / "outputs/c16/expanded/pack"
SUPPORT = ROOT / "outputs/c22/support"
GOOGLE = ROOT / "outputs/speciesnet_colab_check"
PACK_NAME = "SWG_SpeciesNet_v1.zip"
MODEL_SHA = "d099632044e92a0446869e06e5eb282e24706d5266b4acf5b42f5f23e2b50ade"
LABEL_SHA = "e0c41415d9b29dfd6d2e2494205d1197d28595cc6f69cb129495f9827155547e"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack():
    info = read(GOOGLE / "info.json")
    assert info["version"] == "4.0.3a" and info["type"] == "always_crop"
    assert digest(GOOGLE / info["classifier"]) == MODEL_SHA
    assert digest(GOOGLE / info["classifier_labels"]) == LABEL_SHA
    assert digest(PACK / "rows.json") == read(PACK / "pack.json")["files"]["rows.json"]
    assert digest(SUPPORT / "rows.json") == read(SUPPORT.parent / "support_features.json")["rows"]
    meta = read(PACK / "rows.json")
    sup = read(SUPPORT / "rows.json")
    splits = {"train": meta["train"] + meta["extra"] + sup, "val": meta["val"]}
    folds = read(ROOT / "reports/colab/C22/metrics.json")["sites"]
    for key in ("image_id", "crop_id", "location", "seq_id"):
        assert not ({r[key] for r in splits["train"]} & {r[key] for r in splits["val"]})
    paths = {}
    def add(base, rows):
        for row in rows:
            pair = (base / row["path"], row["sha256"])
            if row["crop_id"] in paths:
                assert paths[row["crop_id"]][1] == pair[1]
            paths[row["crop_id"]] = pair
    kit = ROOT / "outputs/handoffs/2026-11-18/CameraTrapML_Colab_Kit"
    for split in splits:
        add(kit, [json.loads(line) for line in (kit / "data" / (split + ".jsonl")).read_bytes().splitlines()])
    for base in (ROOT / "outputs/c15/data", ROOT / "outputs/c16/extension"):
        add(base, read(base / "candidates.json"))
    add(SUPPORT, sup)
    partial = HANDOFF / (PACK_NAME + ".tmp")
    manifest = []
    with ZipFile(partial, "w", ZIP_STORED, allowZip64=True) as z:
        for split, rows in splits.items():
            assert len({r["crop_id"] for r in rows}) == len(rows)
            ns = Counter(r["image_id"] for r in rows)
            assert (len(ns),len(rows)) == ((4721,5211) if split=="train" else (600,680))
            for row in rows:
                source, expected = paths[row["crop_id"]]
                payload = source.read_bytes()
                assert hashlib.sha256(payload).hexdigest() == expected, str(source)
                target = f'crops/{row["crop_id"]}.png'
                z.writestr(target, payload)
                data = {k:row[k] for k in ("image_id","crop_id","location","seq_id","class_id")}
                manifest.append(dict(data, split=split, path=target, sha256=expected,
                                     fold=folds[row["location"]] if split=="train" else -1))
        z.writestr("rows.json", json.dumps(manifest, separators=(",",":")),compress_type=ZIP_DEFLATED)
        for name in ("info.json", "README.md", "LICENSE", info["classifier"], info["classifier_labels"]):
            z.write(GOOGLE/name, "google/"+name)
        z.write(ROOT/"data/processed/v1/class_map.json","class_map.json")
        z.write(GOOGLE/"SWG-CDLA-Permissive-1.0.txt","SWG-CDLA-Permissive-1.0.txt")
        z.writestr("SOURCES.txt","Camera traps and animal boxes: Saola Working Group, LILA BC, https://lila.science/datasets/swg-camera-traps/\n"
                   "Image files are lossless crops selected from the CameraTrapML C24 train and validation splits.\n"
                   "Classifier and taxonomy: Google SpeciesNet v4.0.3a/1, https://www.kaggle.com/models/google/speciesnet/pyTorch/v4.0.3a/1\n"
                   "Method reference: Rajmohan et al., 2026, https://doi.org/10.1016/j.scitotenv.2026.181926\n")
    partial.replace(HANDOFF / PACK_NAME)

def notebooks():
    expected=digest(HANDOFF/PACK_NAME)
    script=(ROOT/"scripts/speciesnet_swg_colab.py").read_text(encoding="utf-8")
    setup='''from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import shutil, hashlib, zipfile, os, sys, subprocess
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Chọn Runtime → Change runtime type → GPU rồi chạy lại.')
print(torch.cuda.get_device_name(), '· PyTorch', torch.__version__)
DRIVE = Path('/content/drive/MyDrive/SpeciesNet_SWG')
ARCHIVE = DRIVE/'SWG_SpeciesNet_v1.zip'
if not ARCHIVE.is_file():
    raise FileNotFoundError(f'Tải file ZIP vào đúng đường dẫn: {ARCHIVE}')
ROOT = Path('/content/swg_speciesnet_v1')
EXPECTED = 'ARCHIVE_DIGEST'
marker = ROOT/'.ready'
if not marker.exists() or marker.read_text()!=EXPECTED:
    local = Path('/content/swg_speciesnet_inputs.zip')
    print('Đang sao chép và kiểm tra gói từ Drive...', flush=True)
    shutil.copyfile(ARCHIVE, local)
    with local.open('rb') as fh:
        assert hashlib.file_digest(fh,'sha256').hexdigest()==EXPECTED, 'ZIP sai hoặc chưa tải xong'
    ROOT.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(local) as z:
        z.extractall(ROOT)
    marker.write_text(EXPECTED)
    local.unlink()
print('Dữ liệu sẵn sàng:', ROOT)
'''.replace('ARCHIVE_DIGEST',expected)
    install="""import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'onnx2torch==1.5.15', 'onnx>=1.17,<1.21'])
"""
    run="""# Giữ nguyên ba giá trị này khi tiếp tục sau khi ngắt phiên.
RUN_ID = 'run01'
BATCH = 8
EPOCHS = 10
MODE = 'MODE_NAME'
OUT = DRIVE/'results'/MODE/RUN_ID
cmd = [sys.executable, '-u', '/content/speciesnet_swg_colab.py', MODE,
       '--kit', str(ROOT), '--out', str(OUT), '--batch', str(BATCH), '--epochs', str(EPOCHS)]
subprocess.run(cmd, check=True)
"""
    view="""import json
import pandas as pd
m = json.loads((OUT/'metrics.json').read_text())
pd.options.display.float_format = '{:.4f}'.format
display(pd.DataFrame({k: {v: m[k][v] for v in ['correct','images','accuracy','macro_f1','image_balanced_crop_ce']}
                      for k in ['single','sequence']}).T)
our = m['sequence']
print(f"Chênh macro-F1 gộp chuỗi so với mốc C24 93,27%: {100*our['macro_f1']-93.27:+.2f} điểm phần trăm (mốc đã làm tròn).")
if MODE=='base':
    print('Top-1 theo toàn bộ bảng nhãn Google, cấp ảnh sau gộp chuỗi:', our['native_taxonomy_accuracy'])
display(pd.DataFrame({'loài':m['class_order'], 'đúng / 75':our['correct_per_class']}))
print('Kết quả được lưu ở', OUT)
"""
    for mode,number,title in [("base","01","Google SpeciesNet v4.0.3a · trọng số gốc"),("finetune","02","Tinh chỉnh SpeciesNet trên tám loài SWG")]:
        def md(s): return {"cell_type":"markdown","metadata":{},"source":s.splitlines(True)}
        def code(s,hide=False):
            return {"cell_type":"code","metadata":{"cellView":"form"} if hide else {},"source":s.splitlines(True),"execution_count":None,"outputs":[]}
        expl=("Chấm đủ 680 vùng trên 600 ảnh validation. Kết quả chính xét tám loài, lấy logits trước top-k. Có thêm accuracy khi giữ tất cả nhãn của Google."
              if mode=="base" else
              "Áp dụng hướng của Rajmohan và cộng sự (2026) trên SWG. Kế thừa tám cột của head, mở block7 và top convolution. Adam 1e-4, tối đa 10 epoch, patience 5. Chọn epoch theo macro-F1 gộp chuỗi trên fold camera 0 trong train. Khởi tạo lại rồi học trên toàn bộ train với cùng lịch learning rate đến epoch đã chọn. Chỉ chấm validation chính sau refit. Bài gốc dùng dữ liệu Úc, 15 lớp, chọn theo accuracy; cỡ lô và cách chọn checkpoint ở đây phù hợp SWG.")
        cells=[md("# "+title+"\n\n"+expl+"\n\nTrên Drive, tạo thư mục **My Drive/SpeciesNet_SWG** và tải **SWG_SpeciesNet_v1.zip** vào đó. Chọn **Runtime → Change runtime type → GPU**, sau đó **Run all**. Bộ dữ liệu chỉ gồm train và validation. Khi Colab ngắt, chạy lại cùng notebook, thư mục Drive và RUN_ID. Phiên tinh chỉnh tiếp tục từ cuối epoch đã lưu; phiên gốc ghi kết quả sau khi chấm đủ ảnh.\n\n[Nguồn trọng số Google](https://www.kaggle.com/models/google/speciesnet/pyTorch/v4.0.3a/1) · [Bài báo](https://doi.org/10.1016/j.scitotenv.2026.181926) · [Mã WildObs](https://github.com/WildObs/SpeciesNet-FineTuning)"),
               md("### 1. Kết nối Drive và giải nén"),code(setup),md("### 2. Cài thư viện đọc checkpoint Google"),code(install),
               md("### 3. Nạp mã benchmark"),code("%%writefile /content/speciesnet_swg_colab.py\n"+script,True),
               md("### 4. Chạy benchmark\n\nNếu thiếu bộ nhớ GPU, đặt BATCH = 4 và RUN_ID mới, ví dụ 'batch4'."),
               code(run.replace("MODE_NAME",mode)),md("### 5. Xem kết quả"),code(view)]
        nb=dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator="GPU",kernelspec=dict(name="python3",display_name="Python 3"),colab=dict(provenance=[])),cells=cells)
        (HANDOFF/f"{number}_SpeciesNet_{mode}.ipynb").write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf-8")

    attention=(ROOT/"scripts/dussert_mca_colab.py").read_text(encoding="utf-8")
    description="""# Phiên 03 · Self-attention trên các vùng động vật cùng chuỗi

MCA (Multi-Crop Attention) theo Dussert và cộng sự, *Methods in Ecology and Evolution*, 2026. Bản áp dụng cho SWG dùng **SpeciesNet v4.0.3a** và tám nhãn ở phiên 01. Bộ mã hóa và đầu phân loại giữ cố định. Chỉ một khối Transformer (8 head, không mã hóa vị trí) được học trên các vùng của cùng camera và cùng chuỗi. Cấu hình này dùng chuỗi thật, vùng GT, không ghép chuỗi tổng hợp hay mix-up. Bài gốc dùng DINOv2-Large và khảo sát nhiều độ sâu. Phiên này đo lợi ích của ngữ cảnh trên dữ liệu Trường Sơn.

**Chạy độc lập:** dùng lại file **My Drive/SpeciesNet_SWG/SWG_SpeciesNet_v1.zip**. Chọn **Runtime → Change runtime type → GPU**, bấm **Run all** và kết nối Drive. Đặc trưng được lưu từng phần trong Drive. Tiến độ huấn luyện lưu cuối mỗi epoch. Sau khi bị ngắt, dùng lại cùng RUN_ID và cấu hình.

**Giao thức:** tách fold 0 theo camera từ train để chọn epoch theo macro-F1 cấp ảnh, sau đó khởi tạo lại và học trên đủ 4.721 ảnh train. Chấm 600 ảnh validation, 680 vùng, không mở test. Gộp theo ảnh một lần sau attention. Mỗi ảnh có một phiếu khi tính accuracy và macro-F1. CE là trung bình CE vùng trong từng ảnh rồi giữa các ảnh.

[Bài báo](https://doi.org/10.1111/2041-210X.70260) · [Mã kiến trúc của tác giả](https://github.com/gdussert/MCA_Classifier/blob/504d6503a668bc3c6870759a95aa4d868450bb9d/mca_classifier/models.py) · [Classifier Google](https://github.com/google/cameratrapai)
"""
    run_mca="""RUN_ID = 'run01'
BATCH_SEQUENCES = 64
BATCH_CROPS = 8
EPOCHS = 10
OUT = DRIVE/'results'/'dussert_mca'/RUN_ID
CACHE = DRIVE/'cache'/'dussert_mca'
subprocess.run([sys.executable,'-u','/content/dussert_mca_colab.py',
                '--kit',str(ROOT),'--out',str(OUT),'--cache',str(CACHE),
                '--batch',str(BATCH_SEQUENCES),'--extract-batch',str(BATCH_CROPS),
                '--epochs',str(EPOCHS)],check=True)
"""
    show="""import json
import pandas as pd
m = json.loads((OUT/'metrics.json').read_text())
keys = ['independent','mean_sequence','mca_singleton','mca_sequence']
cols = ['correct','images','accuracy','macro_f1','image_balanced_crop_ce','other_frame_correct','other_frame_images']
display(pd.DataFrame({k:{c:m[k][c] for c in cols} for k in keys}).T)
for control in ['mean_sequence','mca_singleton']:
    d = 100*(m['mca_sequence']['macro_f1']-m[control]['macro_f1'])
    print(f'MCA chuỗi trừ {control}: {d:+.2f} điểm phần trăm macro-F1')
print('Mốc C24 gộp chuỗi: 560/600 · macro-F1 93,27% · CE 0,2499')
display(pd.DataFrame({'loài':m['class_order'],**{k:m[k]['correct_per_class'] for k in keys}}))
print('Epoch đã chọn:',m['selected_epoch'],'· Kết quả:', OUT)
"""
    cells=[md(description),md("### 1. Kết nối Drive và dùng lại gói SWG"),code(setup),
           md("### 2. Đọc định dạng checkpoint Google"),code(install),
           md("### 3. Nạp bộ chấm SWG và mã self-attention"),
           code("%%writefile /content/speciesnet_swg_colab.py\n"+script,True),
           code("%%writefile /content/dussert_mca_colab.py\n"+attention,True),
           md("### 4. Trích đặc trưng, chọn epoch, huấn luyện lại và chấm\n\nNếu thiếu VRAM khi trích đặc trưng, giảm BATCH_CROPS xuống 4. Nếu thiếu lúc học attention, giảm BATCH_SEQUENCES xuống 32. Chọn RUN_ID mới khi đổi cấu hình."),
           code(run_mca),md("### 5. Đọc kết quả\n\n**mean_sequence** là gộp điểm theo quy tắc C24 với SpeciesNet gốc. **mca_sequence** là kết quả chính. **mca_singleton** chạy cùng khối MCA đã học nhưng đưa từng vùng vào một mình, để đo giá trị của các vùng còn lại. Cột other_frame_correct đếm số dự đoán đúng trong 175 ảnh có ảnh khác cùng chuỗi. Các cột accuracy và macro_f1 nằm trong khoảng 0–1."),
           code(show)]
    nb=dict(nbformat=4,nbformat_minor=0,metadata=dict(accelerator="GPU",kernelspec=dict(name="python3",display_name="Python 3"),colab=dict(provenance=[])),cells=cells)
    (HANDOFF/"03_Dussert_MCA_sequence.ipynb").write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf-8")

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--notebooks-only",action="store_true")
    args=parser.parse_args()
    HANDOFF.mkdir(parents=True,exist_ok=True)
    if not args.notebooks_only: pack()
    notebooks()
