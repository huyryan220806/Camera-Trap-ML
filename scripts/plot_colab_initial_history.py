"""Render actual epoch metrics; no smoothing, interpolation, or changed scores."""
import argparse
import hashlib
import json
from pathlib import Path


def render_history_file(log_path,output_dir,run_id):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    log_path=Path(log_path);output_dir=Path(output_dir)
    raw=log_path.read_bytes();history=json.loads(raw)
    if not history:raise ValueError('No completed epochs to plot')
    epochs=[r['epoch'] for r in history]
    assert epochs==sorted(set(epochs)), 'Epochs must be unique and increasing'
    best=max(history,key=lambda r:r['validation']['macro_f1'])['epoch']
    initial_path=log_path.parent/'initial_metrics.json'
    initial_sha=None
    if initial_path.exists():
        initial_raw=initial_path.read_bytes();initial=json.loads(initial_raw)
        assert initial['epoch']==0
        initial_sha=hashlib.sha256(initial_raw).hexdigest()
        history=[initial]+history;epochs=[r['epoch'] for r in history]

    output_dir.mkdir(parents=True,exist_ok=True)
    panels=[('image_balanced_crop_ce','Loss theo epoch','Cross-entropy',1),
            ('accuracy','Accuracy theo epoch','Accuracy (%)',100),
            ('macro_f1','Macro-F1 theo epoch','Macro-F1 (%)',100)]
    paths=[]
    for zoom in (True,False):
        fig,axes=plt.subplots(1,3,figsize=(16,5.2))
        fig.subplots_adjust(left=.055,right=.985,bottom=.23,top=.78,wspace=.27)
        fig.suptitle('LỊCH SỬ FINE-TUNING DINOv3',fontsize=18,fontweight='bold',y=.97)
        fig.text(.5,.87,f'{run_id}  |  Chọn checkpoint theo macro-F1 validation  |  Best epoch {best}',ha='center',fontsize=10)
        for ax,(key,title,ylabel,scale) in zip(axes,panels):
            train=[r['train_eval'][key]*scale for r in history]
            val=[r['validation'][key]*scale for r in history]
            ax.plot(epochs,train,'o-',color='#2356c9',lw=2,ms=3,label='Train (eval)')
            ax.plot(epochs,val,'o-',color='#d93c41',lw=2,ms=3,label='Validation')
            ax.axvline(best,color='#328050',ls='--',lw=1.2,label=f'Best epoch {best}')
            ax.set(title=title,xlabel='Epoch',ylabel=ylabel,xlim=(min(epochs)-.4,max(epochs)+.4))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
            if zoom:
                low=min(train+val);high=max(train+val);pad=max((high-low)*.16,.01 if scale==1 else .4)
                ax.set_ylim(max(0,low-pad),high+pad if scale==1 else min(100,high+pad))
            else:ax.set_ylim(0,max(train+val)*1.15 if scale==1 else 100)
            ax.grid(alpha=.2);ax.set_axisbelow(True);ax.legend(fontsize=8,loc='best')
        scale_note='Trục Y phóng to theo dữ liệu; xem bản full_scale để đối chiếu từ 0.' if zoom else 'Trục Y từ 0; accuracy và macro-F1 hiển thị đầy đủ 0–100%.'
        fig.text(.5,.095,('Epoch 0 = R0 trước fine-tuning. ' if initial_sha else '')+'Log thật; train/validation: eval, tắt dropout và augmentation.',ha='center',fontsize=9)
        fig.text(.5,.045,scale_note,ha='center',fontsize=9,color='#555555')
        path=output_dir/('training_history.png' if zoom else 'training_history_full_scale.png')
        fig.savefig(path,dpi=160,facecolor='white');plt.close(fig);paths.append(path)
    provenance=dict(source_log_sha256=hashlib.sha256(raw).hexdigest(),run_id=run_id,epochs=epochs,best_epoch=best,
                    selected_by='maximum validation macro_f1, earliest tie',smoothed=False,source_initial_metrics_sha256=initial_sha,
                    training_curve='train_eval, dropout disabled, no augmentation',
                    files=[p.name for p in paths],test_evaluated=False)
    (output_dir/'training_history_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    return paths


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('log',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--run-id',required=True)
    a=p.parse_args()
    for path in render_history_file(a.log,a.out,a.run_id):print(path)
