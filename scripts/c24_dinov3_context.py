"""Apply the matched DINOv3-S probe to the preregistered C24 neighboring crops."""
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import c24_dinov3 as dino
from c19_balanced import SequenceGroups


def run():
    context = dino.ROOT / "outputs/c24/context"
    source = context / "val_crops.json"
    report = dino.deer.d.read_json(dino.REPORT)
    focal_file = dino.OUT / "scores.npz"
    if dino.sha(focal_file) != report["checkpoint"] or dino.sha(dino.OUT / "model.safetensors") != dino.SHA:
        raise ValueError("DINOv3-S probe/encoder mismatch")
    if dino.sha(dino.__file__) != report["script_sha256"]:
        raise ValueError("DINOv3-S crop preprocessing or feature code changed")
    _, valid, _ = dino.get_rows()
    rows = dino.deer.d.read_json(source)
    paths = {r["crop_id"]: (context / r["path"], r["sha256"]) for r in rows}
    if len(paths) != len(rows):
        raise ValueError("Repeated peer crop")
    ids = [r["crop_id"] for r in valid]
    idx = {ident: i for i, ident in enumerate(ids)}
    use = np.array([idx[r["crop_id"]] for r in rows])
    device = report["device"]
    if device == "cuda":
        dino.torch.cuda.set_per_process_memory_fraction(0.11)
    net = dino.timm.create_model(dino.MODEL, pretrained=False, num_classes=0)
    net.load_state_dict(dino.load_file(str(dino.OUT / "model.safetensors")), strict=True)
    net.eval().requires_grad_(False).to(device)
    if device == "cuda":
        net.half()
    x = dino.features("val_peer", rows, paths, net, device)
    metric = dino.deer.gap.ParentMetrics(valid)
    with np.load(focal_file) as a:
        np.testing.assert_array_equal(a["val_crop_ids"], ids)
        np.testing.assert_array_equal(a["labels"], metric.truth)
        peer = softmax(x @ a["coef"].T + a["intercept"], axis=1)
        p = a["val_scores"].copy()
        p[use] = .75 * p[use] + .25 * peer
    np.testing.assert_allclose(p.sum(1), 1)
    seq = SequenceGroups(valid).pool(p)
    output = dino.OUT / "context_scores.npz"
    dino.save(output, ids=ids, peer_ids=[r["crop_id"] for r in rows], peer=peer, val_scores=p, sequence_crop_scores=seq)
    result = dict(model=dino.MODEL, context_manifest=dino.sha(source),
                  available_crops=len(use), available_images=len(set(r["image_id"] for r in rows)),
                  images=len(metric.ids), crops=len(valid), peer_fraction=.25, test_evaluated=False,
                  predictions=dino.sha(output), focal_scores=report["checkpoint"], code=dino.sha(__file__))
    with np.load(output) as a:
        np.testing.assert_array_equal(a["ids"], ids)
        np.testing.assert_allclose(SequenceGroups(valid).pool(a["val_scores"]), a["sequence_crop_scores"])
        for mode, key in (("single","val_scores"), ("sequence","sequence_crop_scores")):
            scores, pred = metric.get(a[key])
            result[mode] = dict(scores, correct_by_class=np.bincount(metric.truth[pred==metric.truth], minlength=8).tolist())
    dino.deer.d.write_json(dino.REPORT.with_name("dinov3_context.json"), result)
    print(result, flush=True)


if __name__ == "__main__":
    dino.torch.set_num_threads(1)
    with threadpool_limits(limits=2):
        run()
