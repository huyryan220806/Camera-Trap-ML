"""Compare the C23 reference classifiers with the identical fixed DINOv2 peer channel."""
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import c24_context_eval as context
from benchmark_c23_backbones import MODELS, OUT as PROBES


def run():
    d = context.c23.deer
    rows = context.parents()["val"]
    metric = d.gap.ParentMetrics(rows)
    burst = context.SequenceGroups(rows)
    ref = d.d.read_json(context.c23.REPORT/"benchmark_verified.json")
    audit = d.d.read_json(context.OUT/"val_evidence.json")
    data = context.OUT/"val_evidence.npz"
    if d.d.sha(data) != audit["sha256"]:
        raise ValueError("Peer evidence checksum failed")
    out = {}
    ids = [r["crop_id"] for r in rows]
    with np.load(data) as e:
        np.testing.assert_array_equal(e["ids"],ids)
        peer, available = e["peer"], e["available"]
    anchors = {}
    for n,name in enumerate(MODELS):
        with np.load(PROBES/f"probe_{n}.npz") as z:
            np.testing.assert_array_equal(z["image_ids"],metric.ids)
            np.testing.assert_array_equal(z["labels"],metric.truth)
            anchors[name] = (z["single_crop_scores"],ref["models"][name])
    with np.load(context.c23.OUT/"single_validation.npz") as z:
        np.testing.assert_array_equal(z["image_ids"],metric.ids)
        np.testing.assert_array_equal(z["labels"],metric.truth)
        anchors["C23"] = (z["crop_scores"],ref["c23"])
    pack = d.d.read_json(d.PACK/"pack.json")
    weights = d.ROOT/"outputs/c14_20261122/bioclip2/open_clip_model.safetensors"
    if d.d.sha(weights)!=pack["bio"]:
        raise ValueError("BioCLIP contrastive scale weights changed")
    with safe_open(str(weights), framework="numpy") as z:
        scale = np.exp(float(z.get_tensor("logit_scale")))
    with np.load(d.PACK/"val.npz") as z:
        anchors["BioCLIP 2 zero-shot"]=(softmax(scale*z["text"],axis=1),ref["zero_shot"])
    predictions = {}
    for n,(name,(anchor,reference)) in enumerate(anchors.items()):
        p = np.where(available[:,None],.75*anchor+.25*peer,anchor)
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        out[name] = {}
        for mode, apply in (("single",lambda v:v),("sequence",burst.pool)):
            baseline,_ = metric.get(apply(anchor))
            for key, value in baseline.items():
                np.testing.assert_allclose(value,reference[mode][key],atol=2e-6)
            scores,pred = metric.get(apply(p))
            counts=np.bincount(metric.truth[pred==metric.truth],minlength=8)
            out[name][mode]=dict(**scores, correct_per_class=counts.tolist())
            predictions[f"model_{n}_{mode}"]=apply(p)
    file=context.OUT/"controls.npz"
    context.vision.save(file,ids=ids,model_names=list(out),**predictions)
    audit_file=context.REPORT/"context_controls.json"
    d.d.write_json(audit_file,dict(models=out,protocol="Common peer predictions from the same frozen DINOv2-L/14 probe for all focal classifiers",
                                  peer_view=.25, fallback="Original scores when no peer",
                                  prediction_sha=d.d.sha(file),evidence_sha=audit["sha256"],test_evaluated=False))
    for k,result in out.items():
        print(k,result["sequence"]["correct"],result["sequence"]["macro_f1"])


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
