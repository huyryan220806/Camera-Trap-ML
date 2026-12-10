"""Package the exact C16 feature training experiment, example checkpoint and Colab notebook."""
import ast
import hashlib
import json
from pathlib import Path
import textwrap
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]


def notebook():
    cells=[]
    def add(kind,s):
        src=textwrap.dedent(s).strip()
        c=dict(id=f"c16-{len(cells)}",cell_type=kind,metadata={},source=src.splitlines(keepends=True))
        if kind=="code":
            ast.parse(src)
            c.update(outputs=[],execution_count=None)
        cells.append(c)
    add("markdown","""
        # C16 · Nhận dạng loài trên địa điểm mới
        Đặt `CameraTrapML_C16.zip` và `CameraTrapML_C16.zip.sha256` vào `MyDrive/CameraTrapML_Colab/`.
        Gói có sẵn đặc trưng của các encoder cố định, checkpoint chính và các số đo. CPU đủ để huấn luyện lại head.
        """)
    add("code","""
        import hashlib, json, shutil, subprocess, sys, zipfile
        from pathlib import Path
        from google.colab import drive
        from IPython.display import Image, display
        drive.mount('/content/drive')
        home_c16=Path('/content/drive/MyDrive/CameraTrapML_Colab')
        archive=home_c16/'CameraTrapML_C16.zip'
        with archive.open('rb') as inp:
            digest=hashlib.file_digest(inp,'sha256').hexdigest()
        assert digest==archive.with_suffix('.zip.sha256').read_text().split()[0]
        src=Path('/content/CameraTrapML_C16').resolve()
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                dest=(src/info.filename).resolve()
                assert dest.is_relative_to(src) and not info.is_dir()
                dest.parent.mkdir(parents=True,exist_ok=True)
                with z.open(info) as inp,dest.open('wb') as out: shutil.copyfileobj(inp,out)
        display(Image(filename=str(src/'report/duong_hoc_C16.png')))
        display(Image(filename=str(src/'report/duong_hoc_C16plus.png')))
        """)
    add("markdown","""
        ## Train lại từ đặc trưng
        Chọn số địa điểm và nhánh kernel trên train, sau đó chạy seed chính, đối chứng bỏ DINOv2 và hai seed kiểm tra. File kết quả của mỗi lượt hoàn thành được kiểm SHA-256 và dùng lại nếu ngắt Colab. Lượt dở bắt đầu lại. Đồ thị bên dưới lấy từ log vừa tính.
        """)
    add("code","""
        import importlib.metadata as md
        subprocess.run([sys.executable,'-m','pip','install','-q','open_clip_torch==2.32.0','timm==1.0.15','scikit-learn==1.7.2'],check=True)
        versions=[sys.version,*(md.version(k) for k in ('numpy','scipy','scikit-learn','torch','torchvision'))]
        tag=hashlib.sha256(repr(versions).encode()).hexdigest()[:10]
        out=home_c16/'runs'/('C16_'+digest[:10]+'_'+tag)
        def run(script,*args):
            subprocess.run([sys.executable,'-u',str(src/'scripts'/script),*map(str,args)],cwd=src,check=True)
        run('c16_train.py','--pack',src/'pack','--features',src/'features','--out',out/'fit')
        run('report_c16.py','report','--pack',src/'pack','--features',src/'features','--fit',out/'fit','--out',out/'report',
            '--reference',src/'report/reference.json','--base-scores',src/'report/C15_validation.npz')
        print(out)
        report=json.loads((out/'report/audit.json').read_bytes())['runs']['C16_43']
        print('Epoch khôi phục / dừng',report['selected'],report['stop'])
        print('Validation',report['point']['val'])
        print('Chênh CE, accuracy và macro-F1',report['gaps'])
        print('Đạt tất cả tiêu chí',report['approved'])
        display(Image(filename=str(out/'report/duong_hoc_C16.png')))
        """)
    add("markdown","""
        ## Kiểm tra phần ảnh train bổ sung
        C16+ dùng chung ảnh validation và đặc trưng train gốc. Ô này ghép các tệp có sẵn với phần train mới, học lại với cùng kiến trúc đã chọn cho C16 và đo các chỉ số trên cùng 600 ảnh validation.
        """)
    add("code","""
        ext=src/'expanded'
        for sub,names in [('pack',['train.npz','val.npz','text.npz']),
                          ('features',['train.npz','train.sha256','val.npz','val.sha256'])]:
            for n in names:
                if not (ext/sub/n).exists():
                    shutil.copyfile(src/sub/n,ext/sub/n)
        run('c16_extra_fit.py','fit','--pack',ext/'pack','--features',ext/'features',
            '--selection',out/'fit/train_selection.json','--out',out/'plus_fit')
        run('report_c16_extra.py','--pack',ext/'pack','--features',ext/'features','--fit',out/'plus_fit',
            '--parent-fit',out/'fit','--parent-report',out/'report','--supplement',ext/'supplement.json','--out',out/'report')
        display(Image(filename=str(out/'report/duong_hoc_C16plus.png')))
        import numpy as np
        for run_name, folder in [('C16_43','fit'),('C16plus_43','plus_fit')]:
            with np.load(src/'models'/run_name/'validation.npz') as saved, np.load(out/folder/run_name/'validation.npz') as repeat:
                assert np.array_equal(saved['image_ids'],repeat['image_ids'])
                same=int(np.sum(saved['predicted']==repeat['predicted']))
            print(f'{run_name} · {same}/600 dự đoán trùng với lần chạy tham chiếu')
        """)
    p=ROOT/"notebooks/CameraTrapML_C16.ipynb"
    p.write_text(json.dumps(dict(cells=cells,metadata={"colab":{"name":p.name},"kernelspec":{"name":"python3","display_name":"Python 3"}},
                                 nbformat=4,nbformat_minor=5),ensure_ascii=False,indent=2),encoding="utf8")
    return p


def main():
    nb=notebook()
    out=ROOT/"outputs/c16"
    report=ROOT/"reports/colab/C16"
    handoff=ROOT/"outputs/handoffs/2026-11-22"
    prev=handoff/"CameraTrapML_C15.zip"
    if hashlib.sha256(prev.read_bytes()).hexdigest()!=prev.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError("Unexpected C15 archive")
    files={nb.name:nb}
    for n in ("c16_views","c16_train","c16_predict","c16_extra_fit","report_c16_extra","report_c16","report_c15"):
        files["scripts/"+n+".py"]=ROOT/"scripts"/(n+".py")
    files["features/binding.json"]=out/"features/binding.json"
    for s in ("train","extra","val"):
        for ext in (".npz",".sha256"): files["features/"+s+ext]=out/"features"/(s+ext)
    for n in ("reference.json","PROTOCOL.md","KET_QUA.md","audit.json","duong_hoc_C16.png",
              "C16_PLUS.md","duong_hoc_C16plus.png","plus_audit.json","extra_review.json"):
        files["report/"+n]=report/n
    files["report/C15_validation.npz"]=ROOT/"outputs/c15/final/C15_43/validation.npz"
    for n in ("fit.json","head.npz","validation.npz","history.json","replay.json"):
        files["models/C16_43/"+n]=out/"fit/C16_43"/n
        files["models/C16plus_43/"+n]=out/"expanded_fit/C16plus_43"/n
    for n in ("supplement.json","pack/extra.npz","pack/pack.json","pack/rows.json","features/extra.npz","features/extra.sha256","features/binding.json"):
        files["expanded/"+n]=out/"expanded"/n
    for name in ("sources.json","screen.json","candidates.json"):
        files["expanded/"+name]=out/"extension"/name
    dest=handoff/"CameraTrapML_C16.zip"
    tmp=dest.with_suffix(".tmp")
    with ZipFile(prev) as old,ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=3) as z:
        for key in old.namelist():
            if key.startswith(("pack/","scripts/","src/")) and key not in files:
                z.writestr(key,old.read(key))
        for key,p in files.items(): z.write(p,key)
    with ZipFile(tmp) as z:
        if z.testzip() or any(z.read(k)!=p.read_bytes() for k,p in files.items()): raise ValueError("Package check failed")
    tmp.replace(dest)
    with dest.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
    dest.with_suffix(".zip.sha256").write_text(digest+"  "+dest.name+"\n",encoding="ascii")
    print(dest,dest.stat().st_size)


if __name__=="__main__":
    main()
