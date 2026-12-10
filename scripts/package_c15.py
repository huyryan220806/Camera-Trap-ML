"""Build the self-contained Colab feature-training kit and its checksum."""
import ast
import hashlib
import json
from pathlib import Path
from textwrap import dedent
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]


def write_notebook():
    cells=[]
    def add(kind,s):
        src=dedent(s).strip()
        cell=dict(id=f"c15-{len(cells)}",cell_type=kind,metadata={},source=src.splitlines(keepends=True))
        if kind=="code":
            ast.parse(src)
            cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    add("markdown","""
        # C15 · Nhận dạng loài từ ảnh bẫy camera
        Đặt `CameraTrapML_C15.zip` và `CameraTrapML_C15.zip.sha256` trong `MyDrive/CameraTrapML_Colab/`.
        Notebook có đặc trưng đóng băng của 4.246 ảnh train cũ, 76 ảnh train bổ sung và 600 ảnh validation.
        CPU đủ để train lại các head. Các số đo được tính lại từ log khi bật huấn luyện.
        """)
    add("code","""
        import hashlib, json, os, shutil, subprocess, sys, zipfile
        from pathlib import Path
        from google.colab import drive
        from IPython.display import Image, display
        drive.mount('/content/drive')
        HOME_C15=Path('/content/drive/MyDrive/CameraTrapML_Colab')
        archive=HOME_C15/'CameraTrapML_C15.zip'
        expected=archive.with_suffix('.zip.sha256').read_text().split()[0]
        actual=hashlib.sha256(archive.read_bytes()).hexdigest()
        assert actual==expected, 'Gói C15 sai SHA-256.'
        src=Path('/content/CameraTrapML_C15').resolve()
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                path=(src/info.filename).resolve()
                assert path.is_relative_to(src) and not info.is_dir()
                path.parent.mkdir(parents=True,exist_ok=True)
                with z.open(info) as inp,path.open('wb') as out:
                    shutil.copyfileobj(inp,out)
        display(Image(filename=str(src/'report/duong_hoc_C15.png')))
        """)
    add("markdown","""
        ## Tái lập thí nghiệm
        Chạy ô sau để học C15, C15-R và đối chứng train cũ. Kiểm tra chữ ký đặc trưng trước khi train. Sau khi ngắt kết nối, notebook dùng lại từng run đã hoàn thành trên Drive và bắt đầu lại run đang dở. C15 dùng validation để dừng và chọn checkpoint. Không có ảnh test trong gói.
        """)
    add("code","""
        import importlib.metadata as md
        subprocess.run([sys.executable,'-m','pip','install','-q','open_clip_torch==2.32.0','timm==1.0.15'],check=True)
        versions=[sys.version,*(md.version(k) for k in ('numpy','scipy','scikit-learn','torch','torchvision'))]
        runtime=hashlib.sha256(repr(versions).encode()).hexdigest()[:10]
        out=HOME_C15/'runs'/('C15_'+actual[:10]+'_'+runtime)
        def run(name,*args):
            subprocess.run([sys.executable,'-u',str(src/'scripts'/name),*map(str,args)],cwd=src,check=True)
        run('c15_train.py','--pack',src/'pack','--out',out/'fit')
        run('report_c15.py','--pack',src/'pack','--fit',out/'fit','--reference',src/'report/reference.json','--out',out/'report')
        print('Thư mục kết quả:',out)
        display(Image(filename=str(out/'report/duong_hoc_C15.png')))
        """)
    add("code","""
        audit=json.loads((out/'report/audit.json').read_bytes())
        for name in ('C15_43','C15R_43','C15_base_43'):
            r=audit['runs'][name]
            v=r['point']['val']
            print(name, 'chọn/dừng', r['selected'],r['stopped'],'đúng',v['correct'],
                  'CE',round(v['image_balanced_crop_ce'],4),'accuracy',round(v['accuracy'],4),
                  'macro-F1',round(v['macro_f1'],4),'đạt mọi tiêu chí',r['passed'])
        """)
    nb=dict(cells=cells,metadata=dict(colab=dict(name="CameraTrapML_C15.ipynb"),
            kernelspec=dict(name="python3",display_name="Python 3")),nbformat=4,nbformat_minor=5)
    path=ROOT/"notebooks/CameraTrapML_C15.ipynb"
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding="utf8")
    return path


def main():
    nb=write_notebook()
    folder=ROOT/"outputs/c15"
    report=ROOT/"reports/colab/C15"
    files={nb.name:nb}
    script_names=("c15_train","c15_features","report_c15","c14_species","c14_loss_stop","c14_detail_views",
                  "c14_bio_views","c09_species_heads","c12_species","c12_context","c10_species","c10_views",
                  "c08_early_stop","c08_gap","c08_views","c11_species","c11_views","report_c09")
    for name in script_names:
        f="scripts/"+name+".py"
        files[f]=ROOT/f
    for f in ("src/__init__.py","src/training/__init__.py","src/training/colab_dino_multiview.py",
              "src/training/colab_dino_augment.py","src/training/colab_dino_pool_probe.py"):
        files[f]=ROOT/f
    for f in ("pack.json","val.npz","train.npz","extra.npz","text.npz","rows.json"):
        files["pack/"+f]=folder/"pack"/f
    for f in ("KET_QUA.md","PROTOCOL.md","audit.json","reference.json","duong_hoc_C15.png",
              "visual_review.json","crop_audit.json"):
        files["report/"+f]=report/f
    for model in ("C15_43","C15R_43"):
        for f in ("fit.json","head.npz","history.json","validation.npz","replay.json"):
            files["models/"+model+"/"+f]=folder/"final"/model/f
    dest=ROOT/"outputs/handoffs/2026-11-22/CameraTrapML_C15.zip"
    tmp=dest.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for key,path in files.items(): z.write(path,key)
    with ZipFile(tmp) as z:
        if z.testzip() or any(z.read(key)!=path.read_bytes() for key,path in files.items()):
            raise ValueError("ZIP does not match source files")
    tmp.replace(dest)
    dest.with_suffix(".zip.sha256").write_text(hashlib.sha256(dest.read_bytes()).hexdigest()+"  "+dest.name+"\n",encoding="ascii")
    print(dest,dest.stat().st_size)


if __name__=="__main__":
    main()
