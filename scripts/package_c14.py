"""Build the C14 Colab supplement against the existing C12 handoff."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import textwrap
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def notebook(method):
    nb=json.loads((ROOT/"notebooks/CameraTrapML_C12.ipynb").read_bytes())
    cells=nb["cells"][:9]
    cells[0]["source"]=["# C14 · Nhận dạng loài tại địa điểm camera mới\n",
                        "Nạp mô hình, đối chiếu với 600 ảnh validation và tùy chọn học lại bộ kết hợp."]
    cells[6]["source"]=["## Nạp mã DINOv3 và bộ trọng số gốc của C12\n",
                        "Đặt gói C12 cùng tệp SHA-256 cạnh kit trên Drive. Giữ gói kết quả C05A trong thư mục con `results/`."]
    def add(kind,source):
        s=textwrap.dedent(source).strip()
        c=dict(id=f"c14-{len(cells)}",cell_type=kind,metadata={},source=s.splitlines(keepends=True))
        if kind=="code":
            ast.parse(s)
            c.update(outputs=[],execution_count=None)
        cells.append(c)
    add("markdown","## Nạp gói C14\nĐặt `CameraTrapML_C14.zip` và tệp `.sha256` cạnh gói C12. A, B và C tải trọng số BioCLIP 2 khoảng 1,71 GB ở lần chạy đầu. D, E và F dùng thêm `CameraTrapML_C14_wide.zip` cùng tệp SHA-256 để đối chiếu validation hoặc học lại.")
    add("code", """
        run_command([sys.executable, '-m', 'pip', 'install', '-q', 'open_clip_torch==2.32.0', 'timm==1.0.15'])
        archive=DRIVE_HOME/'CameraTrapML_C14.zip'
        assert file_sha(archive)==archive.with_suffix('.zip.sha256').read_text().split()[0]
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                dst=(SRC/info.filename).resolve()
                assert dst.is_relative_to(SRC) and not info.is_dir()
                dst.parent.mkdir(parents=True,exist_ok=True)
                with z.open(info) as src,dst.open('wb') as out:
                    shutil.copyfileobj(src,out)
        METHOD='__METHOD__'
        ANCHOR=SRC/'c14_anchor'
        MODEL=SRC/'c14_models'/METHOD
        WEIGHTS=DRIVE_HOME/'weights'/'bioclip2_2957b322'
        WIDE=Path('/content/C14_wide')
        FIELD=METHOD.split('_')[0] in ('C14D','C14E','C14F')
        def load_wide():
            wide_zip=DRIVE_HOME/'CameraTrapML_C14_wide.zip'
            assert file_sha(wide_zip)==wide_zip.with_suffix('.zip.sha256').read_text().split()[0]
            with zipfile.ZipFile(wide_zip) as z:
                for info in z.infolist():
                    dst=(WIDE/info.filename).resolve()
                    assert dst.is_relative_to(WIDE) and not info.is_dir()
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(info) as src,dst.open('wb') as out:
                        shutil.copyfileobj(src,out)
        def infer14(*opts):
            script='c14_field.py' if FIELD else 'c14_species.py'
            extra=(['--pixels',WIDE] if '--replay' in opts else []) if FIELD else ['--weights',WEIGHTS]
            run(script,'infer','--kit',KIT,'--c05',C05,'--anchor',ANCHOR,'--model',MODEL,*extra,*opts)
        """.replace("__METHOD__",method))
    add("markdown","## Kiểm tra dự đoán từ ảnh\nDùng cùng gói ảnh ngữ cảnh C12 và tệp SHA-256 đã có. Các chỉ số và sai lệch so với bản lưu sẽ được in sau khi chạy.")
    add("code","load_context()\nif FIELD:\n    load_wide()\ninfer14('--replay','--context',CTX)")
    add("markdown","## Thử ảnh mới\nĐiền ảnh gốc cùng box của một con vật. Các tọa độ tính bằng pixel.")
    add("code","FRAME=''\nBOX=[]\nif FRAME and len(BOX)==4:\n    infer14('--frame',FRAME,'--box',*BOX)")
    add("markdown","## Học lại từ đặc trưng đóng băng\nBật `TRAIN_AGAIN` để trích đặc trưng và học trên 3 seed. Shard ảnh và từng lượt học hoàn thành được lưu trên Drive. Biểu đồ của lượt train lại lấy từ log mới.")
    add("code","""
        import platform, PIL, numpy, sklearn, scipy
        import importlib.metadata as md
        from IPython.display import Image,display
        TRAIN_AGAIN=False
        if TRAIN_AGAIN:
            versions=[sys.version,str(torch.__version__),str(torchvision.__version__),str(torch.version.cuda),
                      torch.cuda.get_device_name(),md.version('open_clip_torch'),md.version('timm'),
                      PIL.__version__,numpy.__version__,sklearn.__version__,scipy.__version__]
            tag=hashlib.sha256(repr(versions).encode()).hexdigest()[:12]
            R=DRIVE_HOME/'runs'/('C14_'+('field_' if FIELD else 'bio_')+tag)
            old,pad,ctx,bio=[R/k for k in ('original','padded','context','bio')]
            run('c08_views.py','--kit',KIT,'--checkpoint',C05,'--out',old,'--workers',0)
            run('c10_views.py','--kit',KIT,'--checkpoint',C05,'--out',pad)
            run('c12_species.py','cache','--kit',KIT,'--c05',C05,'--context',CTX,'--out',ctx)
            common=['--kit',KIT,'--original',old,'--padded',pad,'--context-features',ctx,'--anchor',ANCHOR,'--out',R/'fit']
            if FIELD:
                run('c14_wide_views.py','cache','--kit',KIT,'--c05',C05,'--pixels',WIDE,'--out',R/'wide')
                run('c14_field.py','fit',*common,'--wide',R/'wide')
            else:
                run('c14_bio_views.py','--kit',KIT,'--context',CTX,'--weights',WEIGHTS,'--out',bio)
                run('c14_species.py','fit',*common,'--bio',bio)
            run('report_c14.py','--kit',KIT,'--anchor',ANCHOR,'--fit',R/'fit','--out',R/'report')
            MODEL=R/'fit'/METHOD
            infer14('--replay','--context',CTX)
        chart_dir=R/'report' if TRAIN_AGAIN else SRC/'c14_report'
        display(Image(filename=str(chart_dir/(METHOD.split('_')[0]+'.png'))))
        """)
    nb["cells"]=cells
    path=ROOT/"notebooks/CameraTrapML_C14.ipynb"
    nb["metadata"]["colab"]["name"]=path.name
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding="utf8")
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("fit","anchor","report","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--method",choices=tuple(f"C14{k}_43" for k in "ABCDEF"),default="C14B_43")
    a=parser.parse_args()
    nb=notebook(a.method)
    files={nb.name:nb}
    for name in ("c14_bio_views","c14_species","report_c14","c09_species_heads","c14_field","c14_wide_views","c14_hierarchy","c14_train_review"):
        files[f"scripts/{name}.py"]=ROOT/f"scripts/{name}.py"
    for name in ("head.npz","fit.json","history.json","validation.json"):
        files["c14_anchor/"+name]=a.anchor/name
    for folder in sorted(a.fit.glob("C14*_43")):
        for name in ("head.npz","fit.json","history.json","validation.json","replay.json"):
            files["c14_models/"+folder.name+"/"+name]=folder/name
        if (folder/"raw_frame_check.json").exists():
            files["c14_models/"+folder.name+"/raw_frame_check.json"]=folder/"raw_frame_check.json"
    for name in ("PROTOCOL.md","BANG_KET_QUA.md","KET_QUA.md","audit.json","anh_train_can_xem.jsonl",
                 "ung_vien_chuoi_train_moi.jsonl","train_review_summary.json",*(f"C14{k}.png" for k in "ABCDEF")):
        files["c14_report/"+name]=a.report/name
    a.out.mkdir(parents=True,exist_ok=True)
    dest=a.out/"CameraTrapML_C14.zip"
    tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for key,path in files.items():
            z.write(path,key)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() or any(z.read(k)!=p.read_bytes() for k,p in files.items()):
            raise ValueError("C14 archive verification failed")
    tmp.replace(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{hashlib.sha256(dest.read_bytes()).hexdigest()}  {dest.name}\n",encoding="ascii")
    print(dest,dest.stat().st_size)


if __name__=="__main__":
    main()
