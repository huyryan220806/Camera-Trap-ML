"""Build the small Colab correction supplement and validate its contents."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import textwrap
from zipfile import ZipFile, ZIP_DEFLATED


ROOT=Path(__file__).resolve().parents[1]


def notebook():
    name="CameraTrapML_C14_ValStop.ipynb"
    nb=json.loads((ROOT/"notebooks/CameraTrapML_C14.ipynb").read_bytes())
    cells=nb["cells"][:11]
    cells[0]["source"]=["# C14 · Early stopping trên validation\n",
                        "Chạy theo thứ tự. Dùng lại kit, C05A và các gói C12, C12_context, C14 cùng SHA-256 trên Drive. Đặt thêm CameraTrapML_C14_ValStop.zip và tệp .zip.sha256 cạnh gói C14."]
    cells[9]["source"]=["## Nạp bộ mã và checkpoint C13 dùng chung từ gói C14"]
    old_setup="".join(cells[10]["source"]).split("METHOD=")[0]
    cells[10]["source"]=(old_setup+"ANCHOR=SRC/'c14_anchor'\nWEIGHTS=DRIVE_HOME/'weights'/'bioclip2_2957b322'").splitlines(keepends=True)

    def add(kind,source):
        s=textwrap.dedent(source).strip()
        c=dict(id=f"c14-stop-{len(cells)}",cell_type=kind,metadata={},source=s.splitlines(keepends=True))
        if kind=="code":
            ast.parse(s)
            c.update(outputs=[],execution_count=None)
        cells.append(c)

    add("markdown","## Mở kết quả đã đo\nChọn `detail` để xem DINOv3 với hai góc nhìn cắt sát, hoặc `control` để đối chiếu C14B khi chỉ thay điều kiện dừng. Hai cấu hình đều dùng seed chính 43.")
    add("code","""
        from IPython.display import Image, Markdown, display
        archive=DRIVE_HOME/'CameraTrapML_C14_ValStop.zip'
        assert file_sha(archive)==archive.with_suffix('.zip.sha256').read_text().split()[0]
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                dest=(SRC/info.filename).resolve()
                assert dest.is_relative_to(SRC) and not info.is_dir()
                dest.parent.mkdir(parents=True,exist_ok=True)
                with z.open(info) as inp,dest.open('wb') as out:
                    shutil.copyfileobj(inp,out)
        METHOD='control'
        FAMILY={'control':'C14B_ValStop','detail':'C14_Detail'}[METHOD]
        MODEL=SRC/'loss_stop_models'/(FAMILY+'_43')
        def show_run(model, report):
            meta=json.loads((model/'fit.json').read_bytes())
            audit=json.loads((report/'audit.json').read_bytes())
            print('Đạt toàn bộ tiêu chí triển khai:',model.name in audit['qualified_primary_runs'])
            print('Epoch khôi phục / dừng:',meta['selected_epoch'],meta['stopped_epoch'])
            print('Lý do dừng:',meta['stop_reason'])
            display(Image(filename=str(report/(FAMILY+'.png'))))
        show_run(MODEL,SRC/'loss_stop_report')
        REPORT=SRC/'loss_stop_report'
        """)
    add("markdown","## Tái lập 600 dự đoán từ ảnh\nChạy trên GPU. Lệnh so khớp thứ tự ảnh, nhãn dự đoán từng ảnh và độ lệch điểm so với checkpoint đã lưu. Nhánh control cần trọng số BioCLIP 2.")
    add("code","""
        load_context()
        def verify_model(model):
            entry='c14_loss_stop.py' if METHOD=='detail' else 'c14_species.py'
            extra=[] if METHOD=='detail' else ['--weights',WEIGHTS]
            run(entry,'infer','--kit',KIT,'--model',model,'--c05',C05,'--anchor',ANCHOR,
                '--context',CTX,'--replay',*extra)
        verify_model(MODEL)
        """)
    add("markdown","## Huấn luyện lại\nĐổi `TRAIN_AGAIN=True` nếu cần học lại. Notebook lưu các shard đặc trưng và kết quả của từng seed lên Drive. Biểu đồ sau khi train dùng lịch sử của lần chạy trên Colab.")
    add("code","""
        TRAIN_AGAIN=False
        if TRAIN_AGAIN:
            import importlib.metadata as md
            versions=[sys.version,str(torch.__version__),str(torchvision.__version__),str(torch.version.cuda),
                      torch.cuda.get_device_name(),*(md.version(k) for k in
                      ('Pillow','numpy','scipy','scikit-learn','open_clip_torch','timm'))]
            tag=hashlib.sha256(repr(versions).encode()).hexdigest()[:12]
            cache=DRIVE_HOME/'runs'/('C14_ValStop_cache_'+tag)
            R=DRIVE_HOME/'runs'/('C14_ValStop_'+METHOD+'_'+tag)
            old,pad,ctx=[cache/k for k in ('original','padded','context')]
            run('c08_views.py','--kit',KIT,'--checkpoint',C05,'--out',old,'--workers',0)
            run('c10_views.py','--kit',KIT,'--checkpoint',C05,'--out',pad)
            run('c12_species.py','cache','--kit',KIT,'--c05',C05,'--context',CTX,'--out',ctx)
            source=cache/METHOD
            if METHOD=='detail':
                run('c14_detail_views.py','--kit',KIT,'--c05',C05,'--out',source)
                extra=['--detail',source]
            else:
                run('c14_bio_views.py','--kit',KIT,'--context',CTX,'--weights',WEIGHTS,'--out',source)
                extra=['--bio',source]
            run('c14_loss_stop.py','fit','--method',METHOD,'--kit',KIT,'--original',old,'--padded',pad,
                '--context-features',ctx,'--anchor',ANCHOR,'--out',R/'fit',*extra)
            run('report_c14_loss_stop.py','--fit',R/'fit','--anchor',ANCHOR,'--kit',KIT,'--out',R/'report')
            MODEL=R/'fit'/(FAMILY+'_43')
            verify_model(MODEL)
            show_run(MODEL,R/'report')
            REPORT=R/'report'
        """)
    add("markdown","## Thử một ảnh với checkpoint được giữ lại\nĐiền đường dẫn ảnh và tọa độ pixel của một box. Khi ứng viên chưa đạt các tiêu chí, notebook tự dùng C13-ES cho ảnh mới.")
    add("code","""
        FRAME=''
        BOX=[]   # xmin, ymin, xmax, ymax
        qualified=json.loads((REPORT/'audit.json').read_bytes())['qualified_primary_runs']
        active=MODEL if MODEL.name in qualified else ANCHOR
        print('Đang dùng:',active.name)
        if FRAME and len(BOX)==4:
            opts=['--kit',KIT,'--c05',C05,'--model',active,'--frame',FRAME,'--box',*BOX]
            if active==ANCHOR:
                run('c12_species.py','infer',*opts)
            else:
                entry='c14_loss_stop.py' if METHOD=='detail' else 'c14_species.py'
                extra=[] if METHOD=='detail' else ['--weights',WEIGHTS]
                run(entry,'infer','--anchor',ANCHOR,*extra,*opts)
        """)
    nb["cells"]=cells
    nb["metadata"]["colab"]["name"]=name
    p=ROOT/"notebooks"/name
    p.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding="utf8")
    for c in cells:
        if c["cell_type"]=="code":
            ast.parse("".join(c["source"]))
    return p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("report","fit","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    nb=notebook()
    files={nb.name:nb}
    for n in ("c14_loss_stop","c14_detail_views","c14_site_gallery","report_c14","report_c14_loss_stop"):
        files[f"scripts/{n}.py"]=ROOT/"scripts"/f"{n}.py"
    for n in ("KET_QUA.md","PROTOCOL.md","audit.json","gallery_train_screen.json","C14B_ValStop.png","C14_Detail.png"):
        files[f"loss_stop_report/{n}"]=a.report/n
    for method in ("C14B_ValStop_43","C14_Detail_43"):
        for n in ("head.npz","history.json","fit.json","validation.json","replay.json"):
            files[f"loss_stop_models/{method}/{n}"]=a.fit/method/n
    a.out.mkdir(parents=True,exist_ok=True)
    dest=a.out/"CameraTrapML_C14_ValStop.zip"
    tmp=dest.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for key,p in files.items(): z.write(p,key)
    with ZipFile(tmp) as z:
        if z.testzip() or any(z.read(key)!=p.read_bytes() for key,p in files.items()):
            raise ValueError("Archive validation failed")
    tmp.replace(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{hashlib.sha256(dest.read_bytes()).hexdigest()}  {dest.name}\n",encoding="ascii")
    print(dest,dest.stat().st_size)


if __name__=="__main__":
    main()
