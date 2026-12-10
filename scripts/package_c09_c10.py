"""Package the comparison, original weights and Colab training/inference entry points."""
import argparse
import ast
import hashlib
import json
import os
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "CameraTrapML_C09_C10"
SOURCES = ("scripts/c08_gap.py","scripts/c08_views.py","scripts/c08_early_stop.py","scripts/c09_species_heads.py",
           "scripts/c10_views.py","scripts/c10_species.py","scripts/export_c10_step12.py","scripts/report_c09.py",
           "src/training/colab_dino_augment.py","src/training/colab_dino_multiview.py","src/training/colab_dino_pool_probe.py")


def notebook(default):
    path = ROOT/"notebooks/CameraTrapML_Colab_C08_EarlyStop.ipynb"
    nb = json.loads(path.read_bytes())
    nb["cells"] = nb["cells"][:6]
    nb["cells"][0]["source"] = ["# C09 và C10 · Nhận dạng loài trên ảnh bẫy camera\n",
        "Dùng checkpoint bàn giao để dự đoán hoặc huấn luyện lại trên cùng kit. Chọn GPU và chạy các ô theo thứ tự."]
    def cell(kind,source):
        content = textwrap.dedent(source).strip()
        item = dict(cell_type=kind,metadata={},id=f"c10-{len(nb['cells'])}",source=content.splitlines(keepends=True))
        if kind=="code":
            ast.parse(content)
            item.update(execution_count=None,outputs=[])
        nb["cells"].append(item)
    cell("markdown","""
        ## Nạp gói mô hình

        Đặt `CameraTrapML_C09_C10.zip` và tệp `.zip.sha256` cạnh ZIP kit trong `MyDrive/CameraTrapML_Colab/`.
        Đặt ZIP C05A cũ trong thư mục con `results/`. Sau bước này có thể đối chiếu dự đoán hoặc thử crop riêng.
        """)
    cell("code","""
        import platform, numpy, sklearn, PIL
        archive = DRIVE_HOME/'CameraTrapML_C09_C10.zip'
        assert file_sha(archive) == archive.with_suffix('.zip.sha256').read_text().split()[0]
        SRC = Path('/content/CameraTrapML_C09_C10')
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                target = (SRC / info.filename).resolve()
                assert target.is_relative_to(SRC) and not info.is_dir()
                target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(info) as src, target.open('wb') as dst:
                    shutil.copyfileobj(src,dst)
        old = DRIVE_HOME/'results/COLAB_C05A_photo_seed43_result_20261119T081815.zip'
        CK = SRC/'C05A.pt'
        with zipfile.ZipFile(old) as z:
            with z.open('COLAB_C05A_photo_seed43/best_model.pt') as src, CK.open('wb') as dst:
                shutil.copyfileobj(src,dst)
        assert file_sha(CK)=='041ea0c96d77f26544b11c515370bdb3496f928eb7c2d5f9add61e1e9e1e5351'
        os.chdir(SRC)
        def run(*args):
            run_command([sys.executable,'-u',*map(str,args)])
        METHOD = '__DEFAULT__'
        MODEL = SRC/'models'/METHOD
        SCRIPT = SRC/'scripts'/('c10_species.py' if METHOD.startswith('C10') else 'c09_species_heads.py')
        print(METHOD, json.loads((MODEL/'validation.json').read_text())['metrics'])
        """.replace("__DEFAULT__",default))
    cell("markdown","## Đối chiếu trên 600 ảnh validation")
    cell("code","run(SCRIPT,'infer','--kit',KIT,'--model',MODEL,'--checkpoint',CK,'--replay')")
    cell("markdown","## Thử crop riêng\n\nĐiền một hoặc nhiều đường dẫn crop của cùng một ảnh và cùng một loài.")
    cell("code","""
        CROPS = []  # Ví dụ ['/content/crop1.png']
        if CROPS:
            run(SCRIPT,'infer','--kit',KIT,'--model',MODEL,'--checkpoint',CK,'--crop',*CROPS)
        """)
    cell("markdown","""
        ## Học lại từ ảnh (tùy chọn)

        Đặt `TRAIN_AGAIN = True` để trích đặc trưng và fit lại. Cache được ghi theo cấu hình runtime trên Drive.
        Chọn họ C09 để tái lập A/B/C hoặc C10 để tái lập phương án sáu lượt ảnh. `C10` là checkpoint
        do early stopping chọn. `C10_step12` dùng đúng trọng số head bước 12 của C08 để đối chiếu ở cùng một mốc.
        """)
    cell("code","""
        TRAIN_AGAIN = False
        if TRAIN_AGAIN:
            runtime = [platform.python_version(), torch.__version__, torchvision.__version__, torch.version.cuda,
                       torch.cuda.get_device_name(), PIL.__version__, sklearn.__version__, numpy.__version__]
            tag = hashlib.sha256(repr(runtime).encode()).hexdigest()[:12]
            RUN = DRIVE_HOME/'runs'/('C09_C10_'+tag)
            CACHE = RUN/'four_views'
            BASE = SRC/'baseline'
            run('scripts/c08_views.py','--kit',KIT,'--checkpoint',CK,'--out',CACHE,'--workers',0)
            if METHOD.startswith('C10'):
                AUX = RUN/'padded320'
                OUT = RUN/'fit_C10'
                run('scripts/c10_views.py','--kit',KIT,'--checkpoint',CK,'--out',AUX)
                run(SCRIPT,'fit','--kit',KIT,'--cache',CACHE,'--padded',AUX,'--baseline',BASE,'--out',OUT)
                if METHOD == 'C10_step12':
                    run('scripts/export_c10_step12.py','--kit',KIT,'--cache',CACHE,'--padded',AUX,'--baseline',BASE,'--run',OUT)
            else:
                AUX = RUN/'r0_features'
                OUT = RUN/'fit_C09'
                run('-m','src.training.colab_dino_pool_probe','--kit-root',KIT,'--out',AUX,'--extract-only')
                run(SCRIPT,'fit','--kit',KIT,'--cache',CACHE,'--r0-cache',AUX,'--baseline',BASE,
                    '--calibration',SRC/'calibration.json','--out',OUT)
            run('scripts/report_c09.py','--kit',KIT,'--baseline',BASE,'--out',OUT)
            MODEL = OUT/METHOD
            run(SCRIPT,'infer','--kit',KIT,'--model',MODEL,'--checkpoint',CK,'--replay')
            from IPython.display import Image,display
            display(Image(filename=str(MODEL/'training_history.png')))
        """)
    path = ROOT/"notebooks"/(NAME+".ipynb")
    nb["metadata"]["colab"]["name"] = path.name
    path.write_text(json.dumps(nb,indent=2,ensure_ascii=False),encoding="utf8")
    return path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--default",required=True,choices=("C09A","C09B","C09C","C10","C10-R","C10_step12"))
    args=p.parse_args()
    nb=notebook(args.default)
    base=ROOT/"outputs/c08_20261120/earlystop_p5"
    docs=ROOT/"reports/colab/C09_20261121"
    files={name:ROOT/name for name in SOURCES}
    files.update({nb.name:nb,"README.md":docs/"KET_QUA.md","PROTOCOL.md":docs/"PROTOCOL.md",
                  "calibration.json":ROOT/"reports/colab/C08_20261120/fit_one_calibration.json"})
    for name in ("fit.json","head.npz","summary.json","C08_head_validation.json"):
        files["baseline/"+name]=base/name
    for folder in (ROOT/"outputs/c09_20261121/full",ROOT/"outputs/c10_20261121/fit"):
        comparison=json.loads((folder/"comparison.json").read_bytes())
        group=next(iter(comparison["methods"]))[:3]
        for name in ("comparison.json","paired.json"):
            files[f"results/{group}/{name}"]=folder/name
        for method in comparison["methods"]:
            for name in ("fit.json","head.npz","validation.json","history.json","training_history.png","replay.json"):
                path=folder/method/name
                if name!="replay.json" or path.exists():
                    files[f"models/{method}/{name}"]=path
    out=ROOT/"outputs/handoffs/2026-11-21"/(NAME+".zip")
    out.parent.mkdir(exist_ok=True,parents=True)
    tmp=out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for name,path in files.items():
            z.write(path,name)
        for package in ("src/__init__.py","src/training/__init__.py"):
            z.writestr(package,b"")
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert all(z.read(name)==p.read_bytes() for name,p in files.items())
    os.replace(tmp,out)
    sha=hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".zip.sha256").write_text(f"{sha}  {out.name}\n",encoding="ascii")
    print(out,sha)


if __name__=="__main__":
    main()
