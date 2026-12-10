"""Screen species retrieval across train camera locations before validation."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import c14_species as bio
from c12_species import c11, d, gap, prepare


def aggregate(vectors, groups, weights):
    _, idx = np.unique(groups, axis=0, return_inverse=True)
    idx = idx.reshape(-1)
    sums = np.zeros((idx.max()+1, vectors.shape[1]))
    np.add.at(sums, idx, vectors*weights[:, None])
    return sums/np.bincount(idx, weights=weights)[:, None], idx


def make_gallery(x, labels, sites, sequences, weights):
    keys = np.column_stack((labels, sites, sequences))
    sequences_unique = np.unique(keys, axis=0)
    seq_means, _ = aggregate(x, keys, weights)
    site_keys = sequences_unique[:, :2]
    means, _ = aggregate(seq_means, site_keys, np.ones(len(seq_means)))
    classes, locations = np.unique(site_keys,axis=0).T
    center = means.mean(axis=0)
    return bio.unit(means-center).astype(np.float32), classes, locations, center


def gallery_scores(x, gallery, exclude_sites=None):
    vectors, labels, sites, center = gallery
    query = bio.unit(x-center).astype(np.float32)
    scores = np.empty((len(query),8))
    for label in range(8):
        keep = labels==label
        similarity = query @ vectors[keep].T
        if exclude_sites is not None:
            similarity[exclude_sites[:,None]==sites[keep][None,:]]=-np.inf
        closest = np.partition(similarity,-5,axis=1)[:, -5:]
        if not np.isfinite(closest).all():
            raise ValueError("Need five independent reference sites per class")
        scores[:,label]=(closest.sum(axis=1)-closest.max(axis=1))/4
    return scores


def fit_mix(prior, lookup, labels, weights):
    temperature = bio.temperature(lookup, labels, weights)
    gallery = softmax(lookup/temperature,axis=1)
    i = np.arange(len(labels))
    original = prior[i,labels]
    correction = gallery[i,labels]-original

    def loss(alpha):
        return -weights @ np.log(np.maximum(original+alpha*correction, 1e-20)) + .01*alpha**2

    res=minimize_scalar(loss, bounds=(0,.5), method="bounded")
    if not res.success:
        raise ValueError("Gallery weight fit failed")
    alpha=min((0.,float(res.x),.5), key=loss)
    return float(temperature), alpha


def train_reference(a):
    rows, cmap, _ = d.load_data(a.kit)
    rs = rows["train"]
    baseline_meta = d.read_json(a.anchor/"fit.json")
    if d.sha(a.kit/"data/dataset.json")!=baseline_meta["dataset"] or d.sha(a.anchor/"head.npz")!=baseline_meta["files"]["head.npz"]:
        raise ValueError("Invalid C13 reference")
    for cache in (a.original, a.padded, a.context_features, a.detail):
        contract=d.read_json(cache/"binding.json")
        if contract["dataset"]!=baseline_meta["dataset"] or contract["class_map"]!=cmap:
            raise ValueError("Unexpected feature dataset")
    with np.load(a.anchor/"head.npz") as ck:
        x, prior, _ = prepare(*(gap.load_cache(p,"train",rs) for p in (a.original,a.padded,a.context_features)),ck)
        anchor=c11.probabilities(x,prior,ck)
    features = gap.load_cache(a.detail,"train",rs)[0]
    features = bio.unit(features.mean(axis=1, dtype=float))
    labels = np.array([r["class_id"] for r in rs])
    _, sites = np.unique([r["location"] for r in rs],return_inverse=True)
    _, sequences = np.unique([r["seq_id"] for r in rs],return_inverse=True)
    weights = np.asarray([r["sample_weight"] for r in rs])
    folds,_ = c11.group_folds(rs,43)
    oof, counts = np.zeros_like(anchor),np.zeros(len(rs),dtype=int)
    learned = []
    for k in range(c11.FOLDS):
        tr, held = np.flatnonzero(folds!=k), np.flatnonzero(folds==k)
        if np.intersect1d(sites[tr],sites[held]).size:
            raise ValueError("A held site appears in the gallery")
        gallery = make_gallery(features[tr],labels[tr],sites[tr],sequences[tr],weights[tr])
        z = gallery_scores(features[tr],gallery,sites[tr])
        temp, alpha = fit_mix(anchor[tr],z,labels[tr],weights[tr]/weights[tr].sum())
        gallery_p = softmax(gallery_scores(features[held],gallery)/temp,axis=1)
        oof[held] = (1-alpha)*anchor[held] + alpha*gallery_p
        counts[held] += 1
        learned.append(dict(fold=k,temperature=temp,alpha=alpha,held_locations=len(set(sites[held]))))
    if not np.all(counts==1):
        raise ValueError("Incomplete evaluation on train")
    metrics=gap.ParentMetrics(rs)
    ref, mixed=metrics.get(anchor)[0],metrics.get(oof)[0]
    verified=d.read_json(a.anchor/"history.json")[baseline_meta["selected_step"]-1]["train"]
    if any(abs(ref[k]-verified[k])>1e-7 for k in ("accuracy","macro_f1",c11.CE)):
        raise ValueError("C13 train reference mismatch")
    passed=bool(mixed["correct"]>ref["correct"] and mixed["macro_f1"]>=ref["macro_f1"] and mixed[c11.CE]<ref[c11.CE])
    d.write_json(a.out,dict(train_reference=ref,train_held_site_gallery=mixed,folds=learned,
                            advance=passed,validation_scores_used=False,test_used=False))
    print(mixed, "advance", passed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("kit","anchor","original","padded","context-features","detail","out"):
        parser.add_argument("--"+field, type=Path, required=True)
    with threadpool_limits(limits=4):
        train_reference(parser.parse_args())
