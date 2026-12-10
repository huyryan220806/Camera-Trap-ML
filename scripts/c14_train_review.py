"""Prepare train-only review examples and reserve sequence candidates for a future data release."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from c12_species import c11,d,gap,prepare


def lines(p):
    return [json.loads(b) for b in p.read_bytes().splitlines()]


def write_lines(p,records):
    p.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf8")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("kit","original","padded","context-features","anchor","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    rows,cmap,_=d.load_data(a.kit)
    train=rows["train"]
    with np.load(a.anchor/"head.npz") as ck:
        x,prior,_=prepare(*(gap.load_cache(p,"train",train) for p in (a.original,a.padded,a.context_features)),ck)
        p=c11.probabilities(x,prior,ck)
    parents=gap.ParentMetrics(train)
    scores=np.zeros((len(parents.ids),8))
    np.add.at(scores,parents.idx,p)
    scores/=parents.n[:,None]
    predicted=scores.argmax(1)
    if not np.array_equal(predicted,parents.get(p)[1]):
        raise ValueError("Different aggregation for parent predictions")
    original=lines(root/"data/processed/train_expansion_w6_v1/b2/train.jsonl")
    lookup=defaultdict(list)
    for r in original: lookup[r["image_id"]].append(r)
    selected=[]
    for c in range(8):
        wrong=np.where((parents.truth==c)&(predicted!=c))[0]
        sites,seqs=set(),set()
        for i in wrong[np.argsort(scores[wrong,c],kind="stable")]:
            items=lookup[parents.ids[i]]
            r=items[0]
            if r["seq_id"] in seqs or r["location"] in sites: continue
            sites.add(r["location"]); seqs.add(r["seq_id"])
            selected.append(dict(image_id=r["image_id"],species=cmap[str(c)],predicted=cmap[str(predicted[i])],
                source="locked_train",sequence=r["seq_id"],location=r["location"],path=r["quality"]["local_path"],
                boxes=[z["bbox_xyxy"] for z in items],score_for_label=float(scores[i,c]),review_status="pending"))
            if len(sites)==6: break
    a.out.mkdir(parents=True,exist_ok=True)
    write_lines(a.out/"anh_train_can_xem.jsonl",selected)
    locked_seqs={r["seq_id"] for rs in rows.values() for r in rs}
    locked_ids={r["image_id"] for rs in rows.values() for r in rs}
    protected_sites={r["location"] for r in rows["val"]}
    choices=lines(root/"data/processed/w5_candidates_v1/decisions.jsonl")
    exposed_seqs=locked_seqs|{r["sequence_id"] for r in choices if r.get("selection_state")=="selected"}
    # The W5 decisions already assign all original validation and test locations outside train_candidate.
    candidates=[r for r in choices if r["source_split"]=="train" and r["decision"]=="train_candidate"
                and r["selection_state"]=="not_selected_sequence_representative_or_cap"
                and r["image_id"] not in locked_ids and r["sequence_id"] not in exposed_seqs and r["location"] not in protected_sites]
    names={r["image_id"]:r for r in lines(root/"data/processed/v1/manifest_v1.jsonl") if r["split"]=="train"}
    def rank(r):
        return hashlib.sha256(("C14-seed43:"+r["image_id"]).encode()).digest()
    pools=defaultdict(lambda:defaultdict(deque))
    used=set()
    for r in sorted(candidates,key=rank):
        if r["sequence_id"] in used: continue
        used.add(r["sequence_id"])
        pools[r["label"]][r["location"]].append(r)
    picked=[]
    for label,by_site in sorted(pools.items()):
        site_order=sorted(by_site,key=lambda site:rank(by_site[site][0]))
        count=0
        while count<40 and any(by_site.values()):
            for site in site_order:
                if not by_site[site]: continue
                r=by_site[site].popleft()
                source=names[r["image_id"]]
                picked.append(dict(image_id=r["image_id"],species=label,location=site,sequence=r["sequence_id"],
                                   source_split="train",url=source["url"],boxes=source["boxes"],status="metadata_only"))
                count+=1
                if count==40: break
    write_lines(a.out/"ung_vien_chuoi_train_moi.jsonl",picked)
    d.write_json(a.out/"train_review_summary.json",dict(train_review=len(selected),train_review_by_class=dict(Counter(r["species"] for r in selected)),
                 reserve=len(picked),reserve_by_class=dict(Counter(r["species"] for r in picked)),new_sequences=len({r["sequence"] for r in picked}),
                 new_images_used_in_c14=0))
    print(len(selected),len(picked),dict(Counter(r["species"] for r in picked)))


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()
