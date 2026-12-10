"""Markdown tables from reports/osr16/osr16_test.json -> reports/osr16/RESULTS.md."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/osr16"
NAMES = {"sn_zs": "SpeciesNet zero-shot", "sn_mca": "SpeciesNet + MCA", "sn_lin": "SpeciesNet + linear",
         "dino_lin": "DINOv3 + linear", "bio_lin": "BioCLIP 2.5 + linear"}
BASE = ["msp", "maxlogit", "energy", "negent", "maha++", "knn", "nnguide", "vim"]


def ci(r, k):
    c = r.get(k + "_ci")
    return f"{r[k]:.3f}" + (f" [{c[0]:.3f}, {c[1]:.3f}]" if c else "")


def main():
    d = json.loads((REPORT / "osr16_test.json").read_bytes())
    res = d["results"]
    get = {(r["head"], r["agg"], r["score"]): r for r in res}
    heads = list(NAMES)
    out = ["# SWG-16 open-set results (test 1,440 known images + 1,363 unknown images)", "",
           f"Scored once under reports/osr16/PROTOCOL.json. Bootstrap: {d['boot']} paired location "
           f"resamples, seed {d['seed']}. AUROC: known test vs unknown; higher is better.", ""]
    out += ["## Closed set (16 classes)", "", "| Model | Image acc | Image macro-F1 | Seq. acc | Seq. macro-F1 |",
            "|---|---|---|---|---|"]
    for h in heads:
        i, s = get[(h, "image", "msp")], get[(h, "sequence", "msp")]
        out.append(f"| {NAMES[h]} | {i['acc']:.3f} | {i['macro_f1']:.3f} | {s['acc']:.3f} | {s['macro_f1']:.3f} |")
    for agg in ("image", "sequence"):
        out += ["", f"## AUROC by level, {agg} level", "",
                "| Model | Score | All | Near | Mid | Far | FPR95 (all) | OSCR (all) |", "|---|---|---|---|---|---|---|---|"]
        for h in heads:
            best = max(BASE, key=lambda s: get[(h, agg, s)]["auroc_all"])
            for s in sorted({best, "msp", "energy", "gres", "energy+gres", best + "+gres"} &
                            {r["score"] for r in res}, key=lambda s: (s != "msp", s)):
                r = get[(h, agg, s)]
                tag = " (best base)" if s == best else ""
                out.append(f"| {NAMES[h]} | {s}{tag} | {ci(r, 'auroc_all')} | {ci(r, 'auroc_near')} | "
                           f"{ci(r, 'auroc_mid')} | {ci(r, 'auroc_far')} | {r['fpr95_all']:.3f} | {r['oscr_all']:.3f} |")
    out += ["", "## Every score (AUROC all, image / sequence)", "", "| Model | " + " | ".join(
        s for s in get_scores(res)) + " |", "|---|" + "---|" * len(get_scores(res))]
    for h in heads:
        out.append(f"| {NAMES[h]} | " + " | ".join(
            f"{get[(h, 'image', s)]['auroc_all']:.3f} / {get[(h, 'sequence', s)]['auroc_all']:.3f}"
            for s in get_scores(res)) + " |")
    (REPORT / "RESULTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def get_scores(res):
    seen = []
    for r in res:
        if r["score"] not in seen:
            seen.append(r["score"])
    return seen


if __name__ == "__main__":
    main()
