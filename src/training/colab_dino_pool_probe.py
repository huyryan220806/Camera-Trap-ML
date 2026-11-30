"""C07P: frozen DINOv3 CLS / CLS+mean-patch probes on the locked Colab kit.

Extract features once; fit six predeclared regularized linear heads. No test data.
Restart skips verified feature shards and completed candidates. An interrupted
head fit restarts from zero (L-BFGS internal state is not claimed to be resumed).
"""
from __future__ import annotations
import argparse
import inspect
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import DataLoader, Dataset
try:
    import colab_base as d  # standalone notebook bundle
except ImportError:
    from src.training import colab_dino_augment as d

FORMAT = 'CAMERATRAP_DINO_POOL_PROBE_V1'
RECIPES = ('cls', 'cls_patch')
# Pilot 1e-4/1e-3 overfit badly; retain their receipts, use the declared stronger grid.
LAMBDAS = (1e-2, 1e-1, 1.)


def atomic_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


class Crops(Dataset):
    def __init__(self, root, rows):
        self.root, self.rows, self.tf = Path(root), rows, d.transform('none')

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]; path = self.root / r['path']
        d.require(d.sha(path) == r['sha256'], 'Crop hash changed: ' + r['crop_id'])
        with Image.open(path) as im:
            d.require(im.mode == 'RGB' and list(im.size) == r['crop_size'], 'Crop format changed')
            return self.tf(im)


def pooled_features(backbone, images):
    f = backbone.forward_features(images)
    return torch.cat([f['x_norm_clstoken'], f['x_norm_patchtokens'].mean(1)], dim=1)


def extract(model, root, rows, folder, feature_binding, device, batch=32, workers=0):
    """Each 256-crop shard commits data before its hash receipt; reruns are safe."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    arrays, logits = [], []
    model.eval(); model.requires_grad_(False)
    for start in range(0, len(rows), 256):
        rs = rows[start:start + 256]; ids = [r['crop_id'] for r in rs]
        path = folder / f'{start:06d}.npz'; receipt = path.with_suffix('.json')
        expected = dict(binding=feature_binding, crop_ids=ids)
        if receipt.exists():
            rec = d.read_json(receipt)
            d.require(rec['expected'] == expected and path.is_file() and d.sha(path) == rec['sha256'],
                      'Feature cache changed; use a new output directory')
        else:
            fs, ls = [], []
            loader = DataLoader(Crops(root, rs), batch_size=batch, num_workers=workers, shuffle=False)
            with torch.inference_mode():
                for xs in loader:
                    x = pooled_features(model.backbone, xs.to(device)).float()
                    fs.append(x.cpu().numpy()); ls.append(model.head(x[:, :384]).float().cpu().numpy())
            atomic_npz(path, features=np.concatenate(fs), reference_logits=np.concatenate(ls))
            d.write_json(receipt, dict(expected=expected, sha256=d.sha(path)))
        with np.load(path, allow_pickle=False) as data:
            f, l = data['features'], data['reference_logits']
            d.require(f.shape == (len(rs), 768) and l.shape == (len(rs), 8)
                      and np.isfinite(f).all() and np.isfinite(l).all(), 'Invalid feature cache')
            arrays.append(f); logits.append(l)
        print(f'Features {folder.name}: {min(start + 256, len(rows))}/{len(rows)}', flush=True)
    return np.concatenate(arrays), np.concatenate(logits)


def standardize_train(x, weights):
    """Statistics fitted only on train, with total weight one per parent image."""
    mean = np.average(x, axis=0, weights=weights)
    var = np.average((x - mean) ** 2, axis=0, weights=weights)
    return mean, np.maximum(np.sqrt(var), 1e-6)


def objective(theta, x, y, weights, strength):
    w = theta[:-8].reshape(x.shape[1], 8); b = theta[-8:]
    logits = x @ w + b; normalizer = logsumexp(logits, axis=1)
    loss = float(np.dot(weights, normalizer - logits[np.arange(len(y)), y]))
    p = np.exp(logits - normalizer[:, None]); p[np.arange(len(y)), y] -= 1
    p *= weights[:, None]
    reg = .5 * strength * np.sum(w * w)
    grad = np.concatenate([(x.T @ p + strength * w).ravel(), p.sum(0)])
    return loss + reg, grad


def score(theta, x, rows, cmap):
    logits = x @ theta[:-8].reshape(x.shape[1], 8) + theta[-8:]
    return d.metrics_from_logits(torch.from_numpy(logits), rows, cmap)


def history_evaluator(x, rows):
    """Vectorized parent metrics for logging; same definitions as the auditor."""
    groups = {}; ids = []; truth = []
    for r in rows:
        if r['image_id'] not in groups:
            groups[r['image_id']] = len(groups); truth.append(r['class_id'])
        ids.append(groups[r['image_id']])
    ids = np.asarray(ids); truth = np.asarray(truth)
    counts = np.bincount(ids); crop_y = np.array([r['class_id'] for r in rows])
    def evaluate(theta):
        logits = x @ theta[:-8].reshape(x.shape[1],8) + theta[-8:]
        norm = logsumexp(logits,axis=1)
        ce = norm-logits[np.arange(len(rows)),crop_y]
        scores = np.zeros((len(groups),8))
        np.add.at(scores,ids,np.exp(logits-norm[:,None])/counts[ids,None])
        pred=scores.argmax(1); cm=np.bincount(truth*8+pred,minlength=64).reshape(8,8)
        den=cm.sum(0)+cm.sum(1)
        f1=np.divide(2*np.diag(cm),den,out=np.zeros(8,dtype=float),where=den!=0)
        return dict(image_balanced_crop_ce=float(np.sum(ce/counts[ids])/len(groups)),
                    accuracy=float(np.mean(pred==truth)),macro_f1=float(f1.mean()),images=len(groups),crops=len(rows))
    return evaluate


def fit_head(features, rows, cmap, recipe, strength, maxiter=1000, callback=None):
    width = 384 if recipe == 'cls' else 768
    w = np.asarray([r['sample_weight'] for r in rows['train']], dtype=np.float64)
    mean, std = standardize_train(features['train'][:, :width].astype(np.float64), w)
    x = {s: (features[s][:, :width].astype(np.float64) - mean) / std for s in ('train', 'val')}
    y = np.asarray([r['class_id'] for r in rows['train']]); w /= w.sum()
    metric = {s:history_evaluator(x[s],rows[s]) for s in ('train','val')}
    history = []; start = time.monotonic()
    def record(theta):
        tr = metric['train'](theta)
        va = metric['val'](theta)
        history.append(dict(iteration=len(history), train_eval=tr, validation=va,
                            train_objective=objective(theta, x['train'], y, w, strength)[0],
                            seconds=time.monotonic() - start))
        if callback is not None: callback(history)
    initial = np.zeros((width + 1) * 8, dtype=np.float64); record(initial)
    # No validation signal enters the gradient, stopping rule, or normalizer.
    result = minimize(objective, initial, args=(x['train'], y, w, strength), jac=True,
                      method='L-BFGS-B', callback=record,
                      options=dict(maxiter=maxiter, gtol=1e-6, ftol=1e-10, maxls=30))
    theta = result.x
    return dict(theta=theta, mean=mean, std=std, history=history,
                train=score(theta, x['train'], rows['train'], cmap),
                validation=score(theta, x['val'], rows['val'], cmap),
                optimizer=dict(success=bool(result.success), message=str(result.message),
                               iterations=int(result.nit), objective=float(result.fun),
                               gradient_inf_norm=float(np.max(np.abs(result.jac)))))


def plot_history(history, out, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout='constrained')
    for ax, key, label in zip(axes, ('image_balanced_crop_ce', 'accuracy', 'macro_f1'),
                              ('Cross-entropy', 'Accuracy (%)', 'Macro-F1 (%)')):
        scale = 1 if key == 'image_balanced_crop_ce' else 100
        for split, color, name in [('train_eval', '#17644c', 'Train eval'), ('validation', '#2b6eaa', 'Validation')]:
            ax.plot([r['iteration'] for r in history], [r[split][key] * scale for r in history],
                    color=color, label=name)
        ax.set(xlabel='L-BFGS iteration (not epoch)', ylabel=label, ylim=(0, None if scale == 1 else 100))
        ax.grid(alpha=.2); ax.legend()
    fig.suptitle(title + '\nFrozen backbone; raw metrics, no smoothing; final iterate selected within each fit')
    fig.savefig(out, dpi=150); plt.close(fig)


class Probe(torch.nn.Module):
    def __init__(self, backbone, recipe, mean, std, theta):
        super().__init__(); self.backbone = backbone; self.recipe = recipe
        for key, value in [('mean', mean), ('std', std), ('theta', theta)]:
            self.register_buffer(key, torch.as_tensor(value, dtype=torch.float64))
        self.requires_grad_(False); self.eval()

    def forward(self, xs):
        f = pooled_features(self.backbone, xs).double()[:, :len(self.mean)]
        x = (f - self.mean) / self.std
        return x @ self.theta[:-8].reshape(len(self.mean), 8) + self.theta[-8:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kit-root', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--backbone-checkpoint', type=Path)
    p.add_argument('--batch', type=int, default=32); p.add_argument('--workers', type=int, default=0)
    p.add_argument('--maxiter', type=int, default=1000)
    p.add_argument('--extract-only', action='store_true')
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    d.require(a.batch > 0 and 0 <= a.workers <= 8 and a.maxiter >= 1, 'Invalid resource settings')
    c = dict(d.DEFAULT, run_id='COLAB_C07P_pool_probe', trainable_blocks=0)
    rt = d.runtime(a.device, c); d.seed_all(43)
    rows, cmap, _ = d.load_data(a.kit_root); base_binding = d.binding(a.kit_root, c)
    model = d.load_model(a.kit_root, c, a.device)
    backbone_sha = d.R0_SHA
    if a.backbone_checkpoint:
        ck = torch.load(a.backbone_checkpoint, map_location='cpu', weights_only=True)
        d.require(ck['format'] == d.FORMAT and ck['class_map'] == cmap and
                  ck['binding']['dataset_sha256'] == base_binding['dataset_sha256'], 'Checkpoint dataset/format mismatch')
        model.load_state_dict(ck['model'], strict=True); backbone_sha = d.sha(a.backbone_checkpoint)
    feature_binding = dict(dataset_sha256=base_binding['dataset_sha256'], model_sha256=backbone_sha,
                           base_code_sha256=base_binding['code_sha256'], vendor=base_binding['vendor'],
                           extraction_sha256=d.digest([inspect.getsource(Crops), inspect.getsource(pooled_features), inspect.getsource(extract)]),
                           preprocessing='locked_256_square_no_augmentation_fp32', runtime=rt)
    binding = dict(feature_binding=feature_binding, code_sha256=d.sha(__file__), class_map=cmap,
                   recipes=list(RECIPES), lambdas=list(LAMBDAS), maxiter=a.maxiter,
                   optimizer='L-BFGS-B/train-only stopping', scaler='train-parent-weighted',
                   scipy_version=__import__('scipy').__version__, test_evaluated=False)
    bound_path = a.out / 'binding.json'
    if bound_path.exists(): d.require(d.read_json(bound_path) == binding, 'Code/config/runtime changed; use a new output directory')
    else: d.write_json(bound_path, binding)
    features, baseline = {}, {}
    for split in ('train', 'val'):
        features[split], logits = extract(model, a.kit_root, rows[split], a.out / 'features' / split,
                                          feature_binding, a.device, a.batch, a.workers)
        baseline[split] = d.metrics_from_logits(torch.from_numpy(logits), rows[split], cmap)
    d.write_json(a.out / 'baseline.json', baseline)
    if a.extract_only: return
    summaries = []
    with threadpool_limits(limits=2):
        for recipe in RECIPES:
            for strength in LAMBDAS:
                name = f'{recipe}_lambda{strength:g}'; folder = a.out / 'candidates' / name
                folder.mkdir(parents=True, exist_ok=True); receipt = folder / 'complete.json'
                if receipt.exists():
                    rec = d.read_json(receipt)
                    d.require(rec['binding_sha256'] == d.digest(binding), 'Candidate binding changed')
                    for f, h in rec['files'].items(): d.require(d.sha(folder / f) == h, 'Candidate artifact changed')
                else:
                    def progress(h):
                        if h[-1]['iteration'] % 10 == 0:
                            print(name, 'iteration', h[-1]['iteration'], 'val', h[-1]['validation'], flush=True)
                            d.write_json(folder / 'progress.json', h)
                    fit = fit_head(features, rows, cmap, recipe, strength, a.maxiter, progress)
                    atomic_npz(folder / 'head.npz', theta=fit['theta'], mean=fit['mean'], std=fit['std'])
                    for key in ('history', 'validation', 'train', 'optimizer'): d.write_json(folder / f'{key}.json', fit[key])
                    plot_history(fit['history'], folder / 'training_history.png', name)
                    names = ['head.npz', 'history.json', 'validation.json', 'train.json', 'optimizer.json', 'training_history.png']
                    d.write_json(receipt, dict(binding_sha256=d.digest(binding), files={f:d.sha(folder/f) for f in names}))
                opt = d.read_json(folder / 'optimizer.json')
                summaries.append(dict(candidate=name, recipe=recipe, strength=strength,
                                      train=d.read_json(folder / 'train.json')['metrics'],
                                      validation=d.read_json(folder / 'validation.json')['metrics'], optimizer=opt))
                d.write_json(a.out / 'summary.json', dict(candidates=summaries, complete=False, test_evaluated=False))
    eligible = [s for s in summaries if s['optimizer']['success']]
    d.require(bool(eligible), 'No converged head; inspect optimizer records, no winner exported')
    best = max(eligible, key=lambda s:s['validation']['macro_f1'])
    folder = a.out / 'candidates' / best['candidate']
    with np.load(folder / 'head.npz', allow_pickle=False) as head:
        probe = Probe(model.backbone, best['recipe'], head['mean'], head['std'], head['theta']).to(a.device)
    d.save_checkpoint(a.out / 'best_model.pt', dict(format=FORMAT, binding=binding, recipe=best['recipe'],
                                                   state_dict=probe.state_dict(), class_map=cmap, candidate=best))
    (a.out / 'best_model.sha256').write_text(d.sha(a.out / 'best_model.pt') + '\n')
    d.write_json(a.out / 'summary.json', dict(candidates=summaries, selected=best, complete=True,
                 selection='highest validation macro-F1 among converged final fits; six fixed candidates',
                 baseline={k:v['metrics'] for k,v in baseline.items()}, test_evaluated=False))
    print('SELECTED', json.dumps(best), flush=True)


if __name__ == '__main__': main()
