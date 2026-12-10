"""reports/osr16/osr16_analysis.json -> reports/osr16/ANALYSIS.md"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = json.loads((ROOT / "reports/osr16/osr16_analysis.json").read_bytes())
HEAD = {"sn_zs": "SpeciesNet zero-shot", "sn_mca": "SpeciesNet + MCA", "sn_lin": "SpeciesNet + linear",
        "dino_lin": "DINOv3 + linear", "bio_lin": "BioCLIP 2.5 + linear"}


def f(x, d=3):
    return f"{x:.{d}f}"


def p(x, n):
    return f"<{1 / n:.0e}" if x == 0 else (f"{x:.3f}" if x >= 0.001 else f"{x:.1e}")


def main():
    n = A["boot"]
    sp = A["species"]
    o = sp["overall"]
    L = ["# SWG-16 open-set: post-hoc analyses of the once-scored test", "",
         "Source: reports/osr16/osr16_test.json. Scores rebuilt with the locked val choices; every point AUROC "
         "and the stored CIs were re-checked before these numbers were computed. Image level unless stated. "
         f"Bootstrap: the same {n} paired location draws (seed {A['seed']}).", "",
         "## A. Does SpeciesNet already know the unknown animals?", "",
         f"Over its own 2,498 classes, SpeciesNet's image-level top-1 names the unknown animal for "
         f"**{o['named'] * 100:.1f}%** of the {o['unknown_images']} unknown images (same genus or group: "
         f"{o['same_genus'] * 100:.1f}%), and calls it one of the 16 known taxa for {o['top1_known16'] * 100:.1f}%. "
         f"For comparison, it names the correct known species on {o['known_test_top1_correct'] * 100:.1f}% of known "
         "test images.", "",
         "### AUROC by subset of unknown images (vs all 1,440 known test images)", "",
         "| Subset | n (near/mid/far) | Energy (zero-shot) | gres | MCA gres | DINOv3 kNN | BioCLIP maha++ |",
         "|---|---|---|---|---|---|---|"]
    names = {"named": "SpeciesNet names it", "not_named": "SpeciesNet does not name it",
             "named_species_level": "named, species-level label", "top1_is_known16": "SpeciesNet top-1 is a known taxon",
             "identified_species": "identified species", "unidentified_groups": "unidentified_* groups"}
    for g, r in sp["split"].items():
        b = r["by_level"]
        cell = lambda key: f"{f(r[key]['auroc'])} [{f(r[key]['ci'][0])}, {f(r[key]['ci'][1])}]"
        L.append(f"| {names[g]} | {r['n_images']} ({b['near']}/{b['mid']}/{b['far']}) | {cell('sn_zs_energy')} | "
                 f"{cell('sn_zs_gres')} | {cell('sn_mca_gres')} | {cell('dino_lin_knn')} | {cell('bio_lin_maha++')} |")
    L += ["", "Paired difference gres - zero-shot energy on each subset (same draws):", "",
          "| Subset | gres - energy | 95% CI | p | MCA gres - energy | 95% CI | p |", "|---|---|---|---|---|---|---|"]
    for g, r in sp["split"].items():
        a, b = r["paired_sn_zs_gres_minus_sn_zs_energy"], r["paired_sn_mca_gres_minus_sn_zs_energy"]
        L.append(f"| {names[g]} | {a['delta']:+.4f} | [{a['ci'][0]:+.4f}, {a['ci'][1]:+.4f}] | {p(a['p'], n)} | "
                 f"{b['delta']:+.4f} | [{b['ci'][0]:+.4f}, {b['ci'][1]:+.4f}] | {p(b['p'], n)} |")
    L += ["", "### Per unknown species", "",
          "Named = SpeciesNet top-1 is the species (or its group for unidentified/genus labels). "
          "Accepted = share of the species' images scored as known at the 95%-TPR threshold (lower is better).", "",
          "| Level | Species | n | Named | Top-1 known | Absorbed by (16-way) | Median mass16 | Accepted gres | "
          "Accepted energy | AUROC energy | AUROC gres | AUROC MCA gres |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {"near": 0, "mid": 1, "far": 2}
    for r in sorted(sp["per_species"], key=lambda r: (order[r["level"]], -r["n_images"])):
        ab = r["absorbed_by_16"][0]
        L.append(f"| {r['level']} | {r['label']} | {r['n_images']} | {f(r['speciesnet_named'], 2)} | "
                 f"{f(r['speciesnet_top1_known16'], 2)} | {ab[0]} ({ab[1]}) | {f(r['median_mass16'], 3)} | "
                 f"{f(r['accepted_at_gres_fpr95'], 2)} | {f(r['accepted_at_energy_fpr95'], 2)} | "
                 f"{f(r['auroc_sn_zs_energy'])} | {f(r['auroc_sn_zs_gres'])} | {f(r['auroc_sn_mca_gres'])} |")
    L += ["", "## B. Paired bootstrap of AUROC differences", "",
          f"Delta = difference of point AUROCs; 95% paired bootstrap CI; two-sided bootstrap p (resolution 1/{n}); "
          "Holm within each family.", ""]
    for fam, rows in A["paired"]["families"].items():
        L += [f"### {fam} ({len(rows)} tests)", "", "| Comparison | Level | Delta | 95% CI | p | p Holm |",
              "|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['comparison']} | {r['level']} | {r['delta']:+.4f} | [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | "
                     f"{p(r['p'], n)} | {p(r['p_holm'], n)} |")
        L.append("")
    out = ROOT / "reports/osr16/ANALYSIS.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
