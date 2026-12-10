"""Build the C11 Colab notebook and handoff from the measured run."""
import argparse
import ast
import hashlib
import json
import os
import textwrap
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def notebook(method="C11B_43"):
    family=method[:3]
    name="CameraTrapML_"+family
    nb=json.loads((ROOT/"notebooks/CameraTrapML_C09_C10.ipynb").read_bytes())
    cells=nb["cells"][:6]
    cells[0]["source"]=[f"# {family} · Loss và độ ổn định trên SWG\n",
                         "Nạp mô hình đã học, đối chiếu dự đoán từ ảnh và tùy chọn huấn luyện lại trên ba seed."]
    def add(kind,source):
        text=textwrap.dedent(source).strip()
        c=dict(cell_type=kind,id=f"c11-{len(cells)}",metadata={},source=text.splitlines(keepends=True))
        if kind=="code":
            ast.parse(text)
            c.update(outputs=[],execution_count=None)
        cells.append(c)
    add("markdown","""
        ## Nạp mô hình

        Đặt ZIP C11 và tệp SHA cạnh ZIP kit cũ trên Drive. Giữ ZIP kết quả C05A trong thư mục con `results/`.
        Checkpoint C06A nằm trong gói C11. Mặc định xem C11B seed 43.
        """ if family=="C11" else """
        ## Nạp mô hình

        Đặt ZIP C12 và SHA cạnh kit cũ trong Drive. Giữ ZIP kết quả C05A trong thư mục con `results/`.
        Để chạy lại validation hoặc học head, đặt thêm ZIP ngữ cảnh C12 và tệp SHA cùng thư mục.
        Để thử ảnh gốc và box riêng, chỉ cần chạy phần chuẩn bị và ô thử ảnh.
        """)
    add("code","""
        archive = DRIVE_HOME/'__NAME__.zip'
        assert file_sha(archive) == archive.with_suffix('.zip.sha256').read_text().split()[0]
        SRC=Path('/content/__NAME__')
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                path=(SRC/info.filename).resolve()
                assert path.is_relative_to(SRC) and not info.is_dir()
                path.parent.mkdir(parents=True,exist_ok=True)
                with z.open(info) as src,path.open('wb') as dst:
                    shutil.copyfileobj(src,dst)
        C05=SRC/'weights/C05A.pt'
        C05.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(DRIVE_HOME/'results/COLAB_C05A_photo_seed43_result_20261119T081815.zip') as z:
            with z.open('COLAB_C05A_photo_seed43/best_model.pt') as src,C05.open('wb') as dst:
                shutil.copyfileobj(src,dst)
        os.chdir(SRC)
        METHOD='__METHOD__'
        MODEL=SRC/'models'/METHOD
        def run(script,*args):
            run_command([sys.executable,'-u',str(SRC/'scripts'/script),*map(str,args)])
        """.replace("__NAME__",name).replace("__METHOD__",method))
    if family=="C11":
        add("code","""
            C06=SRC/'weights/C06A.pt'
            def infer(*args):
                run('c11_species.py','infer','--kit',KIT,'--model',MODEL,'--c05',C05,'--c06',C06,*args)
            """)
    else:
        add("code","""
            CTX=Path('/content/C12_context')
            def load_context():
                archive=DRIVE_HOME/'CameraTrapML_C12_context.zip'
                assert file_sha(archive)==archive.with_suffix('.zip.sha256').read_text().split()[0]
                with zipfile.ZipFile(archive) as z:
                    for info in z.infolist():
                        dest=(CTX/info.filename).resolve()
                        assert dest.is_relative_to(CTX) and not info.is_dir()
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        with z.open(info) as src, dest.open('wb') as dst:
                            shutil.copyfileobj(src,dst)
            def infer(*args):
                run('c12_species.py','infer','--kit',KIT,'--model',MODEL,'--c05',C05,*args)
            """)
    add("markdown","## Kiểm tra trực tiếp trên ảnh validation")
    replay="infer('--replay')" if family=="C11" else "infer('--replay','--context',CTX)"
    add("code",replay if family=="C11" else "load_context()\n"+replay)
    if family=="C11":
        add("markdown","## Thử crop riêng\n\nNếu có nhiều crop trong danh sách, chúng phải thuộc cùng một ảnh và cùng một loài.")
        add("code","CROPS=[]\nif CROPS:\n    infer('--crop',*CROPS)")
    else:
        add("markdown","## Thử ảnh gốc với box riêng\n\nĐiền đường dẫn ảnh và tọa độ pixel trái, trên, phải, dưới của box.")
        add("code","FRAME=''\nBOX=[]\nif FRAME and len(BOX)==4:\n    infer('--frame',FRAME,'--box',*BOX)")
    add("markdown","""## Học lại và đối chiếu ba seed

        Đổi `TRAIN_AGAIN` thành `True` để trích đặc trưng, học head và vẽ đường cong từ log của runtime này.
        Mỗi shard đặc trưng có biên bản kiểm tra. Sau khi ngắt, fit đã hoàn tất từng seed sẽ được nạp lại.
        Biểu đồ là lịch sử của head B ở seed 43. Phương án A phối hợp các head đã đóng băng và có một kết quả cố định.
        """)
    add("code","""
        import platform, numpy, sklearn, PIL, scipy
        TRAIN_AGAIN=False
        if TRAIN_AGAIN:
            versions=[sys.version, str(torch.__version__),str(torchvision.__version__),torch.version.cuda,
                      torch.cuda.get_device_name(), numpy.__version__,sklearn.__version__,PIL.__version__,scipy.__version__]
            tag=hashlib.sha256(repr(versions).encode()).hexdigest()[:12]
            RUN=DRIVE_HOME/'runs'/('__FAMILY___'+tag)
            original,padded,extra = [RUN/name for name in ('original','padded','extra')]
            run('c08_views.py','--kit',KIT,'--checkpoint',C05,'--out',original,'--workers',0)
            run('c10_views.py','--kit',KIT,'--checkpoint',C05,'--out',padded)
            __CACHE__
            run('__LOWER___species.py','fit','--kit',KIT,'--original',original,'--padded',padded,'--extra',extra,
                '--baseline',SRC/'baseline','--out',RUN/'fit')
            __EARLIER__
            run('report_c11.py','--kit',KIT,'--baseline',SRC/'baseline','--out',RUN/'fit')
            MODEL=RUN/'fit'/METHOD
            __REPLAY__
        from IPython.display import Image,display
        chart='training_history_1se.png' if '_1SE_' in METHOD else 'training_history.png'
        display(Image(filename=str((RUN/'fit' if TRAIN_AGAIN else SRC/'results')/chart)))
        """.replace("__FAMILY__",family).replace("__LOWER__",family.lower()).replace("__REPLAY__",replay)
            .replace("__EARLIER__","" if family=="C11" else
                     "run('c12_earlier.py','--kit',KIT,'--original',original,'--padded',padded,'--extra',extra,'--baseline',SRC/'baseline','--out',RUN/'fit')")
            .replace("__CACHE__","run('c11_views.py','--kit',KIT,'--checkpoint',C06,'--out',extra)" if family=="C11"
                     else "run('c12_species.py','cache','--kit',KIT,'--c05',C05,'--context',CTX,'--out',extra)"))
    nb["cells"]=cells
    path=ROOT/"notebooks"/(name+".ipynb")
    nb["metadata"]["colab"]["name"]=path.name
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding="utf8")
    return path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--c06",type=Path)
    ap.add_argument("--method",choices=("C11B_43","C12A","C12B_43","C12B_1SE_43"),default="C11B_43")
    ap.add_argument("--baseline",type=Path,required=True)
    ap.add_argument("--run",type=Path,required=True)
    a=ap.parse_args()
    family=a.method[:3]
    nb=notebook(a.method)
    files={nb.name:nb}
    if family=="C11":
        if not a.c06: ap.error("C11 requires --c06")
        files["weights/C06A.pt"]=a.c06
    else:
        for filename in ("scripts/c12_species.py","scripts/c12_context.py","scripts/c12_earlier.py","scripts/c12_trace.py"):
            files[filename]=ROOT/filename
    docs=ROOT/"reports/colab/C11_20261122"
    files.update({"README.md":docs/"KET_QUA.md","PROTOCOL.md":docs/"PROTOCOL.md"})
    for name in ("report_c11","report_c09","c08_views","c08_gap","c08_early_stop","c10_views","c10_species","c11_views","c11_species"):
        filename=f"scripts/{name}.py"
        files[filename]=ROOT/filename
    for name in ("colab_dino_augment","colab_dino_multiview","colab_dino_pool_probe"):
        filename=f"src/training/{name}.py"
        files[filename]=ROOT/filename
    for name in ("head.npz","history.json","fit.json","validation.json"):
        files["baseline/"+name]=a.baseline/name
    for name in ("training_history.png","comparison.json","audit.json","binding.json"):
        files["results/"+name]=a.run/name
    if (a.run/"training_history_1se.png").exists():
        files["results/training_history_1se.png"]=a.run/"training_history_1se.png"
    for m in json.loads((a.run/"comparison.json").read_bytes()):
        if m.startswith(family):
            for name in ("head.npz","history.json","fit.json","validation.json","replay.json"):
                if name!="replay.json" or (a.run/m/name).is_file():
                    files[f"models/{m}/{name}"]=a.run/m/name
            for name in ("paired_trajectory.json","paired_trajectory.png","raw_frame_check.json"):
                if (a.run/m/name).exists():
                    files[f"models/{m}/{name}"]=a.run/m/name
    a.out.mkdir(parents=True,exist_ok=True)
    path=a.out/(nb.stem+".zip")
    tmp=path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for name,src in files.items():
            z.write(src,name)
        for name in ("src/__init__.py","src/training/__init__.py"):
            z.writestr(name,b"")
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or any(z.read(k)!=v.read_bytes() for k,v in files.items()):
            raise ValueError("Package verification failed")
    os.replace(tmp,path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".zip.sha256").write_text(f"{digest}  {path.name}\n",encoding="ascii")
    print(path,digest)


if __name__=="__main__":
    main()
