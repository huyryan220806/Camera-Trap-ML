"""C25 step 1 · camera-held (out-of-fold) predictions of session 03 on the 4,721 train images.

Session 03 = Google SpeciesNet v4.0.3a (frozen EfficientNetV2-M + frozen 8-class slice of the
Google classifier) + one Dussert-style Multi-Crop Attention block learned on SWG.

For each outer fold k (the five frozen C22/C24 camera groups):
  * inner holdout h = (k + 1) % 5 picks the epoch (same rule as 03: holdout macro-F1, patience 3,
    at most 10 epochs, seed 43, lr 2e-6), training on folds not in {k, h};
  * the block is re-initialised and refit on all folds != k for that epoch count;
  * fold k is scored once, with sequence context (``mca_sequence``) and as isolated crops.
No crop of camera group k, and no label of it, enters fitting or epoch selection for its scores.

The script also replays the released ``mca_adapter.pt`` (trained on all 4,721 images) on train and
validation, and checks it against the Colab ``validation.npz``. Every stage resumes from its
``*_last.pt`` checkpoint when rerun with the same arguments.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

ZIP_SHA = "2c8a3e1a139b8bb98d7854671b02f403663bd161df358a24037f470758fa1242"
ROWS_SHA = "27f26baf1e3f517e4ae6108e6114cbd06f1155d038afb371e2dfc30a2d5cf7bc"
ADAPTER_SHA = "ea35ca2efc1f24ae4df5baf9da04184509d0d5e34226204a9454afef719ba82e"


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


RELEASED = "outputs/speciesnet_colab_check/dussert_run01/mca_adapter.pt"
STAGED = "outputs/c25/model/mca_adapter.pt"


def adapter_path(root, expected=ADAPTER_SHA):
    """The C25 copy of the session-03 adapter if staged, else the released file; SHA-256 checked."""
    for rel in (STAGED, RELEASED):
        path = Path(root) / rel
        if path.is_file():
            if sha(path) != expected:
                raise ValueError(f"mca_adapter.pt SHA-256 mismatch: {path}")
            return path
    raise FileNotFoundError(f"No session-03 adapter at {STAGED} or {RELEASED} under {root}")


def stage_adapter(root, expected=ADAPTER_SHA):
    """Copy the verified released adapter to the C25 model folder used by predict_c25.py."""
    import shutil
    source = Path(root) / RELEASED
    if sha(source) != expected:
        raise ValueError("mca_adapter.pt SHA-256 mismatch")
    target = Path(root) / STAGED
    if not target.is_file() or sha(target) != expected:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target.with_suffix(".tmp"))
        os.replace(target.with_suffix(".tmp"), target)
    return target


def extract_kit(zip_path, kit):
    if (kit / "rows.json").is_file() and (kit / ".complete").is_file():
        return
    if sha(zip_path) != ZIP_SHA:
        raise ValueError("SWG_SpeciesNet_v1.zip SHA-256 mismatch")
    kit.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(kit)
    rows = json.loads((kit / "rows.json").read_bytes())
    bad = [r["crop_id"] for r in rows if sha(kit / r["path"]) != r["sha256"]]
    if sha(kit / "rows.json") != ROWS_SHA or bad:
        raise ValueError(f"Kit verification failed ({len(bad)} crops)")
    (kit / ".complete").write_text("verified\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                   help="Project root holding outputs/ and the SpeciesNet runners")
    p.add_argument("--out", type=Path, default=None, help="Default: <root>/outputs/c25/mca_oof")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--extract-batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    root = a.root.resolve()
    out = (a.out or root / "outputs/c25/mca_oof").resolve()
    from c25_fusion import require_runners
    require_runners(root, ["scripts/dussert_mca_colab.py", "scripts/speciesnet_swg_colab.py", "outputs/speciesnet_colab_deps"] + ["outputs/handoffs/2026-11-29/SpeciesNet_SWG_Colab/SWG_SpeciesNet_v1.zip"])
    sys.path[:0] = [str(root / "scripts"), str(root / "outputs/speciesnet_colab_deps")]
    import torch
    import dussert_mca_colab as mca
    swg = mca.swg
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    device = "cuda"
    handoff = root / "outputs/handoffs/2026-11-29/SpeciesNet_SWG_Colab"
    kit = root / "outputs/c25/kit"
    extract_kit(handoff / "SWG_SpeciesNet_v1.zip", kit)
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((kit / "rows.json").read_bytes())
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    assert (len(train), len(val)) == (5211, 680)
    folds = np.array([r["fold"] for r in train])

    # 1. SpeciesNet pre-classifier embeddings (same extraction code as the Colab runner).
    swg.seed(43)
    net, indices = swg.model(kit, False, device)
    head = mca.fixed_head(net, indices)
    t0 = time.perf_counter()
    x = mca.memory_bank(net, head, indices, kit, out / "features/train", train, a.extract_batch, device, a.workers)
    vx = mca.memory_bank(net, head, indices, kit, out / "features/validation", val, a.extract_batch, device, a.workers)
    extraction_seconds = time.perf_counter() - t0
    # Timing of the SpeciesNet encoder alone, on 256 validation crops already decoded.
    timing = {}
    with torch.inference_mode():
        images = torch.cat([b for b, _, _ in swg.loader(kit, val[:256], a.extract_batch, 0)])
        torch.cuda.synchronize(); t = time.perf_counter()
        for s in range(0, len(images), a.extract_batch):
            net(images[s:s + a.extract_batch].to(device))
        torch.cuda.synchronize()
        timing["speciesnet_ms_per_crop"] = 1000 * (time.perf_counter() - t) / len(images)
    del net, images
    torch.cuda.empty_cache()
    old = np.concatenate([np.load(f)["features"] for f in
                          sorted((root / "outputs/speciesnet_colab_check/dussert_run01/validation_features").glob("*.npz"))])
    feature_check = dict(max_abs_diff_vs_rtx4060_replay=float(np.abs(old - vx.numpy()).max()))
    print("validation features vs earlier replay:", feature_check, flush=True)

    # 2. Released adapter (fit on all 4,721 images): replay on validation and in-sample on train.
    state = torch.load(stage_adapter(root), map_location="cpu", weights_only=True)
    released = mca.MultiCropAttention(head).to(device)
    released.block.load_state_dict(state["block"])
    train_all, val_all = mca.Sequences(train, x), mca.Sequences(val, vx)
    t = time.perf_counter()
    val_ctx = mca.infer(released, val_all, device, a.batch)
    torch.cuda.synchronize()
    timing["mca_block_ms_per_crop"] = 1000 * (time.perf_counter() - t) / len(val)
    val_single = mca.infer(released, val_all, device, a.batch, singleton=True)
    train_ctx = mca.infer(released, train_all, device, a.batch)
    train_single = mca.infer(released, train_all, device, a.batch, singleton=True)
    _, replay = swg.assess(val, val_ctx)
    with np.load(root / "reports/colab/SpeciesNet/dussert_mca/run01/validation.npz") as colab:
        np.testing.assert_array_equal(replay["image_ids"], colab["image_ids"])
        same = int((replay["single_scores"].argmax(1) == colab["mca_sequence"].argmax(1)).sum())
        replay_check = dict(same_top1=same, max_abs_image_score_diff=float(
            np.abs(replay["single_scores"] - colab["mca_sequence"]).max()))
    print("released adapter replay vs Colab:", replay_check, flush=True)
    assert same == 600, replay_check
    del released

    # 3. Camera-held predictions.
    base = dict(seed=43, epochs=10, sequence_batch=a.batch, lr=2e-6, patience=3, manifest=ROWS_SHA,
                model_sha256=swg.MODEL_SHA, method="03 MCA, nested camera folds")
    oof_ctx, oof_single = np.full((len(train), 8), np.nan), np.full((len(train), 8), np.nan)
    record = []
    for k in range(5):
        h = (k + 1) % 5
        config = dict(base, outer_fold=k, inner_holdout=h)
        fit_ix = np.flatnonzero((folds != k) & (folds != h))
        hold_ix, refit_ix, test_ix = np.flatnonzero(folds == h), np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        pick = lambda ix: mca.Sequences([train[i] for i in ix], x[ix])
        fit, hold, refit, test = map(pick, (fit_ix, hold_ix, refit_ix, test_ix))
        for key in ("location", "seq_id", "image_id"):
            assert {r[key] for r in test.rows}.isdisjoint(r[key] for r in refit.rows)
            assert {r[key] for r in hold.rows}.isdisjoint(r[key] for r in fit.rows)
        _, history = mca.stage(f"fold{k}_select", head, fit, hold, out, config, device, base["epochs"])
        best = max(history, key=lambda r: r["holdout_macro_f1"])["epoch"]
        model, refit_history = mca.stage(f"fold{k}_refit", head, refit, None, out, config, device, best)
        oof_ctx[test_ix] = mca.infer(model, test, device, a.batch)
        oof_single[test_ix] = mca.infer(model, test, device, a.batch, singleton=True)
        record.append(dict(outer_fold=k, inner_holdout=h, selected_epoch=best, fit_crops=len(fit_ix),
                           holdout_crops=len(hold_ix), refit_crops=len(refit_ix), scored_crops=len(test_ix),
                           select_history=history, refit_history=refit_history))
        print(f"fold {k}: epoch {best}", flush=True)
        del model
    assert np.isfinite(oof_ctx).all() and np.isfinite(oof_single).all()
    target = out / "mca_scores.npz"
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, train_crop_ids=[r["crop_id"] for r in train], val_crop_ids=[r["crop_id"] for r in val],
                        folds=folds, oof_sequence=oof_ctx, oof_singleton=oof_single,
                        train_sequence=train_ctx, train_singleton=train_single,
                        val_sequence=val_ctx, val_singleton=val_single)
    os.replace(tmp, target)
    swg.write_json(out / "mca_oof.json", dict(
        folds=record, feature_check=feature_check, replay_check=replay_check, timing=timing,
        extraction_seconds=extraction_seconds, device=torch.cuda.get_device_name(0), torch=str(torch.__version__),
        scores_sha256=sha(target), code_sha256=sha(Path(__file__)), runner_sha256=sha(Path(mca.__file__)),
        helper_sha256=sha(Path(swg.__file__)), adapter_sha256=ADAPTER_SHA, test_evaluated=False))
    print("saved", target, flush=True)


if __name__ == "__main__":
    main()
