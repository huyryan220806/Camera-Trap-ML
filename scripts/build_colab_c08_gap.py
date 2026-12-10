"""Build the C08 notebook from the exact sources used for the local experiment."""
import ast
import argparse
import base64
import copy
import hashlib
import json
import textwrap
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ("src/training/colab_dino_augment.py","src/training/colab_dino_multiview.py",
       "src/training/colab_dino_pool_probe.py","scripts/c08_views.py","scripts/c08_gap.py",
       "scripts/c08_infer.py","scripts/plot_c08_gap.py")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-views",choices=(1,4),type=int,default=1)
    parser.add_argument("--method",choices=("C08","C08_head"),default="C08_head")
    parser.add_argument("--early-stop", action="store_true", help="Build the one-view standalone-head early stopping notebook")
    settings=parser.parse_args()
    if settings.early_stop and (settings.training_views, settings.method) != (1, "C08_head"):
        parser.error("--early-stop uses --training-views 1 --method C08_head")
    original = json.loads((ROOT/"notebooks/CameraTrapML_Colab_C07TTA_FourView.ipynb").read_text(encoding="utf8"))
    cells = []
    def add(kind, source):
        cells.append(dict(cell_type=kind, metadata={}, source=textwrap.dedent(source).strip().splitlines(keepends=True)))
        if kind=="code":
            cells[-1].update(outputs=[], execution_count=None)
            ast.parse("".join(cells[-1]["source"]))
    add("markdown","""
    # C08 · Dừng sớm cho head phân loại loài

    Backbone DINOv3 của C05A được giữ cố định. Head học từ ảnh 256 px và được đánh giá trên bốn lượt suy luận cho mỗi crop.
    Mỗi bước L-BFGS được chấp nhận đều có số đo accuracy, macro-F1 và cross-entropy trên cả train và validation.
    Năm bước liên tiếp không vượt macro-F1 validation tốt nhất sẽ kết thúc lần chạy. Notebook khôi phục checkpoint tốt nhất.
    """ if settings.early_stop else """
    # C08 · So sánh train và validation bằng cùng một cách dự đoán

    C08 giữ backbone C05A. Một head CLS mới học trên train với L2 bằng 0,3.
    Năm fold theo địa điểm trong train dùng để ước lượng nhiệt độ của head.
    Mỗi crop được dự đoán bốn lần ở 256 và 384 px, có ảnh gốc và ảnh lật ngang.
    Có hai tùy chọn khi đo và suy luận. `C08` lấy trung bình đều điểm của head cũ và head mới.
    `C08_head` dùng điểm của head mới. Cấu hình mặc định và thư mục kết quả được in trong ô chuẩn bị.

    Chạy với kit SWG và ZIP kết quả C05A đã có trên Drive. Phần trích đặc trưng dùng GPU.
    Các phần đã hoàn tất được lưu trong Drive để có thể chạy lại sau khi Colab ngắt.
    """)
    cells.extend(copy.deepcopy(original["cells"][1:6]))
    add("markdown","""
    ## Chuẩn bị mã nguồn và trọng số

    Đặt ZIP kết quả C05A vào `MyDrive/CameraTrapML_Colab/results`. Notebook mang sẵn biên bản nhiệt độ của C08,
    đã ước lượng trên năm fold theo địa điểm trong train. Cache và checkpoint được lưu trên Drive.
    """ if settings.early_stop else """
    ## Chuẩn bị mã nguồn và trọng số

    Giữ ZIP C05A trong thư mục `MyDrive/CameraTrapML_Colab/results`.
    Kết quả ghi ở `MyDrive/CameraTrapML_Colab/runs/C08_gap_v1`.
    Khi thay máy hoặc thư viện giữa chừng, đặt tên thư mục run mới để giữ bản cũ.
    """)
    payload={}
    sources = {name: ROOT/name for name in SRC}
    if settings.early_stop:
        sources["scripts/c08_early_stop.py"] = ROOT/"scripts/c08_early_stop.py"
        sources["calibration/fit_one.json"] = ROOT/"reports/colab/C08_20261120/fit_one_calibration.json"
    for name, path in sources.items():
        raw=path.read_bytes()
        payload[name]=[hashlib.sha256(raw).hexdigest(),base64.b64encode(zlib.compress(raw)).decode()]
    code='PAYLOAD = '+repr(payload)+'\n'+textwrap.dedent("""
    import base64, zlib
    SOURCE = Path('/content/CameraTrapML_C08')
    for filename, (digest, packed) in PAYLOAD.items():
        raw=zlib.decompress(base64.b64decode(packed))
        assert hashlib.sha256(raw).hexdigest()==digest
        file=SOURCE/filename
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_bytes(raw)
    for directory in (SOURCE/'src', SOURCE/'src/training'):
        (directory/'__init__.py').touch()
    RUN = DRIVE_HOME/'runs/C08_gap_v1'
    RUN.mkdir(parents=True,exist_ok=True)
    TRAINING_VIEWS = __VIEWS__  # 1 = ảnh 256 px gốc; 4 = cả bốn phiên bản khi fit head
    METHOD = '__METHOD__'
    CACHE = RUN/'features'
    __OUTPUT_SETTINGS__
    archive = DRIVE_HOME/'results/COLAB_C05A_photo_seed43_result_20261119T081815.zip'
    assert file_sha(archive)=='590a3afc453b2f252ad43c86b5652cf8c448e21a175cfff5e83b4283359080eb'
    CK = SOURCE/'C05A.pt'
    with zipfile.ZipFile(archive) as z:
        with z.open('COLAB_C05A_photo_seed43/best_model.pt') as src, CK.open('wb') as dst:
            shutil.copyfileobj(src,dst)
    assert file_sha(CK)=='041ea0c96d77f26544b11c515370bdb3496f928eb7c2d5f9add61e1e9e1e5351'
    def stage(name,*args):
        run_command([sys.executable,'-u',str(SOURCE/'scripts'/name),*map(str,args)])
    """)
    if settings.early_stop:
        output_settings = textwrap.dedent("""
        PATIENCE = 5
        OUT = DRIVE_HOME/'runs/C08_earlystop_v1'/f'patience_{PATIENCE}'
        CALIBRATION = SOURCE/'calibration/fit_one.json'
        print('Thư mục checkpoint có early stopping:', OUT)
        """).strip()
    else:
        output_settings = textwrap.dedent("""
        OUT = RUN/('fit_one' if TRAINING_VIEWS == 1 else 'fit_four')
        print('Head học từ', TRAINING_VIEWS, 'view; suy luận bằng', METHOD, 'ở', OUT)
        """).strip()
    code = code.replace('__OUTPUT_SETTINGS__', output_settings)
    add("code",code.replace('__VIEWS__',str(settings.training_views)).replace('__METHOD__',settings.method))
    add("markdown","""
    ## Trích đặc trưng cho train và validation

    Mỗi 256 crop có một tệp kèm SHA. Chạy lại ô này sẽ tiếp tục từ phần đã xong.
    Nếu GPU hoặc phiên bản thư viện khác với lần tạo cache, đặt `CACHE` và `OUT` sang thư mục mới trước khi chạy.
    """)
    add("code","stage('c08_views.py','--kit',KIT,'--checkpoint',CK,'--out',CACHE)")
    add("markdown","""
    ## Học head và chọn bước dừng

    Macro-F1 được tính theo ảnh gốc trên tám lớp. Nếu hai bước có cùng macro-F1 cao nhất, giữ bước sớm hơn.
    Dấu chấm trên mỗi đường đánh dấu checkpoint được khôi phục. Đường dọc thứ hai đánh dấu bước thực tế dừng.
    """ if settings.early_stop else """
    ## Học head và đo ba chỉ số

    Scaler, head và nhiệt độ đều dùng dữ liệu train. Việc chọn mốc kết thúc của L-BFGS dựa trên hàm mục tiêu train.
    Đường trên biểu đồ là kết quả khi đánh giá lại toàn bộ tập ở mỗi lần cập nhật head cuối, với cùng nhiệt độ và trọng số gộp.
    """)
    add("code","""
    stage('c08_early_stop.py','--kit',KIT,'--cache',CACHE,'--calibration',CALIBRATION,'--out',OUT,'--patience',PATIENCE)
    from IPython.display import Image, display
    display(Image(filename=str(OUT/'head_training_history.png')))
    """ if settings.early_stop else """
    stage('c08_gap.py','--kit',KIT,'--cache',CACHE,'--out',OUT,'--training-views',TRAINING_VIEWS)
    stage('plot_c08_gap.py','--out',OUT,'--method',METHOD)
    from IPython.display import Image, display
    chart = 'head_training_history.png' if METHOD == 'C08_head' else 'training_history.png'
    display(Image(filename=str(OUT/chart)))
    result=json.loads((OUT/'summary.json').read_text())['methods']
    for name in ('C05A','C07TTA','C08','C08_head'):
        print(name, result[name])
    """)
    add("markdown","""
    ## Kiểm tra lại checkpoint trên ảnh validation

    Ô này đọc ảnh và nạp trọng số đã khôi phục, so khớp điểm và nhãn dự đoán với kết quả từ cache.
    Kết quả của head đang dùng nằm ở `methods.C08_head` trong `replay.json`.
    """ if settings.early_stop else """
    ## Nạp lại head và kiểm tra trên ảnh trực tiếp

    So điểm và dự đoán với kết quả đánh giá từ cache trên đủ 600 ảnh. Xem `summary.json` cho từng tập và từng khoảng cách.
    """)
    add("code","stage('c08_infer.py','--kit',KIT,'--checkpoint',CK,'--out',OUT,'--replay')")
    add("markdown","""
    ## Thử trên crop riêng (tùy chọn)

    Điền đường dẫn ảnh đã cắt quanh con vật vào ô dưới. Để dùng trực tiếp checkpoint đã bàn giao,
    giải nén nội dung thư mục `fit` của ZIP vào đúng thư mục `OUT` trên Drive rồi chạy ô chuẩn bị và ô thử này.
    """ if settings.early_stop else """
    ## Thử crop riêng (tùy chọn)

    Nhập đường dẫn một ảnh đã cắt quanh con vật. Nếu muốn dùng head đã bàn giao ngay, giải nén thư mục `fit_one` hoặc `fit_four` từ gói C08 vào thư mục run trên Drive. Chạy ô này sau bước nạp mã và trọng số với đúng `OUT` và `METHOD`.
    """)
    add("code","""
    CROP = ''  # Ví dụ '/content/anh_con_vat.jpg'
    if CROP:
        stage('c08_infer.py','--kit',KIT,'--checkpoint',CK,'--out',OUT,'--method',METHOD,'--crop',CROP)
    """)
    for index,cell in enumerate(cells):
        cell["id"]=f"c08-gap-{index:02}"
        if cell["cell_type"]=="code": ast.parse("".join(cell["source"]))
    name = "CameraTrapML_Colab_C08_EarlyStop.ipynb" if settings.early_stop else "CameraTrapML_Colab_C08_Gap.ipynb"
    original["cells"]=cells
    original["metadata"]["colab"]["name"]=name
    (ROOT/"notebooks"/name).write_text(json.dumps(original,ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
