# Draft: Section 5 (Experiments)

Draft of 10/12/2026. Tables 2–6 are generated from the JSON results by `scripts/osr16_paper_tables.py` into
[tables_sec5.md](tables_sec5.md). Do not retype them; regenerate. Every number in the prose below is also in
[numbers_sec5.json](numbers_sec5.json) under the key given in `{…}`. These tags are removed before submission.
Figures 1–3 are in `figures/osr16/`.

---

## 5 Experiments

### 5.1 Closed-set accuracy

Table 2 reports 16-way accuracy on the 1,440 known test images.

The three SpeciesNet heads are close to each other:
- the zero-shot slice of the global head reaches 0.927 image-level accuracy {closed.sn_zs.image.acc};
- MCA, which attends over the crops of an image, is best at 0.941 {closed.sn_mca.image.acc};
- the linear probe reaches 0.929.

Linear probes on DINOv3 and BioCLIP 2.5 reach only 0.748 and 0.740. Averaging over a sequence adds 0.8–3.9 points,
depending on the head (zero-shot 0.942 {closed.sn_zs.sequence.acc}).

SpeciesNet's lead is expected: these 16 taxa are in its label set, and SWG is public. This is the third
pre-registered hypothesis (H3). We return to the possible exposure to SWG images in Section 6.

### 5.2 Standard open-set evaluation: the vocabulary score wins

Table 3 and the hollow markers in Fig. 1 show the evaluation as normally reported, where unknowns are other species
from the same collection.

**The best vocabulary-free score.** Among the eight vocabulary-free scores, energy on the zero-shot head is best:
- AUROC 0.932 [0.917, 0.945] over all unknowns and 0.903 on near unknowns {std.sn_zs.image.energy.all/near};
- MSP, the usual baseline, is 5–7 points lower at 0.882 / 0.836;
- the DINOv3 and BioCLIP probes stay below 0.77 with any vocabulary-free score.

**gres.** gres reads SpeciesNet's full 2,498-class softmax and beats every vocabulary-free score of every head:
- AUROC 0.978 [0.971, 0.983] overall, 0.966 near {std.sn_zs.image.gres.all/near};
- FPR at 95% TPR drops from 0.466 to 0.138 {std.sn_zs.image.energy/gres.fpr95};
- OSCR rises from 0.885 to 0.915.

**Combinations.** Adding gres to any base score helps every base on every head and level. In the locked analysis,
all 100 paired comparisons are significant after Holm {h1.n_tests, h1.n_sig}.

**Weak backbones.** Imported into the DINOv3 and BioCLIP pipelines, gres lifts the
best vocabulary-free score of each: DINOv3 kNN from 0.725 to 0.959 (kNN+gres), BioCLIP Mahalanobis++ from 0.764 to
0.961 (Mahalanobis+++gres) {full.dino_lin.image.knn+gres.all, full.bio_lin.image.maha+++gres.all}. The imported gres alone reaches 0.978 in both pipelines. At face value, the global vocabulary would turn a
weak open-set detector into the best one in the study. Section 5.3 shows why that reading is wrong.

### 5.3 How much of the unknown set does SpeciesNet already know?

**SpeciesNet names most unknowns.** Over its own 2,498 classes, SpeciesNet's image-level top-1 names the unknown
animal in **83.5%** of the 1,363 unknown images {cov.named}, and puts it in the right genus or group in 86.1%
{cov.same_genus}. Only 7.1% of unknown images get a known taxon as top-1 {cov.top1_known}. For comparison,
SpeciesNet names the correct known species on 88.1% of known test images {cov.known_correct}. The benchmark's
"unknown" animals are, for the global model, almost as familiar as the known ones.

**gres works mainly where SpeciesNet names the animal (Table 4).**
- On the 1,138 named unknowns, gres reaches 0.989, against 0.939 for energy {cov.named.*}.
- On the 225 unknowns SpeciesNet does not name, gres falls to 0.921 and its lead over energy halves
  (+0.050 → +0.025) {cov.*.gres_minus_energy}.

The remaining lead on unnamed images is consistent with a partial leak. Many "not named" images still put their mass
on a close relative, e.g. a congeneric macaque or a different muntjac species.

### 5.4 Under own-taxon removal

**The leakage gap.** Table 5 and the filled markers in Fig. 1 repeat the evaluation with each unknown's own taxon
removed from the vocabulary (Section 4.5). Every vocabulary-reading score loses AUROC: all 216 paired leakage-gap
comparisons (27 distinct vocabulary-reading scores × 4 levels × 2 aggregations; the imported gres of the three
non-SpeciesNet heads is the zero-shot gres and is counted once) are significant after Holm, with losses from 0.009 to 0.191 {gap.*}. For gres on the zero-shot head:
- overall, AUROC falls from 0.978 to **0.915** (−0.062) {gap.sn_zs.gres.all};
- on near unknowns, it falls from 0.966 to **0.857** (−0.109) {gap.sn_zs.gres.near}.

**gres versus energy.** Energy does not read the vocabulary, so OTR leaves it at 0.932 and 0.903. Under OTR, gres is
therefore **significantly worse than energy** (Table 6):
- overall: −0.017, p = 0.002;
- near: −0.046, p < 0.001;
- far: −0.031, p < 0.001;
- mid: gres is still ahead, +0.033, p < 0.001 {pair.gres_vs_energy.sn_zs.image.*}.

The mid-level advantage comes mostly from the 300 murid images (gres 0.955 under OTR vs energy 0.910). With all of
Muridae (37 rows) removed, most murid crops fall onto SpeciesNet's generic rows: "mammal" is the top-1 for 206 of the
303 murid crops and "blank" for 47. Only 8.9% of crops land on a known taxon. The generic rows sit outside the known
set and act as a built-in reject class, which OTR, by design, does not remove. The far-level loss comes mostly from
*unidentified bird*. With all 1,356 bird rows except the known silver pheasant removed, the 309 bird crops also fall
mostly onto "blank" (140) and "mammal" (83), but 17.8% now land on a known taxon. Its AUROC drops by 0.042
(0.988 → 0.946), while energy stays at 0.987 {label.unidentified_bird.*}. [src: F otr_top1]
The MCA head and sequence-level scores show the same pattern (Table 6).

**Combinations.** The combinations no longer add much on the strong heads:
- energy+gres under OTR ties energy on the zero-shot head (0.932 vs 0.932; +0.001, p = 1.0) and on MCA
  (+0.007, p = 0.17);
- the best combination on the zero-shot head (vim+gres, 0.934) is within 0.002 of energy alone.

On the heads whose own scores are weak, the combinations still add a lot under OTR:
- SpeciesNet + linear: energy +0.054;
- DINOv3: +0.235;
- BioCLIP: +0.192, all p < 0.001.

These pipelines borrow SpeciesNet's vocabulary minus the unknown's own taxon. Even so, their best combination under OTR
(DINOv3 Mahalanobis+++gres 0.881, BioCLIP kNN+gres 0.887) stays well below SpeciesNet's own energy (0.932).

**Summary.** Once the unknown's own taxon is removed, nothing that reads the global vocabulary does better than
the strongest score that does not. The 0.04–0.05 AUROC advantage seen in Section 5.2 is almost entirely vocabulary
coverage.

### 5.5 Sequence aggregation

**Locked scores.** Averaging image scores over a camera-trap sequence raises AUROC in 67 of the 68 pre-registered
paired comparisons, 54 of them significant after Holm {seqgain.n_*} (H2). Gains are small but consistent:
- energy: +0.007 to +0.015 across heads;
- gres: +0.004 {seqgain.*}.

The single non-significant all-level case is MSP on the linear probe (+0.003, p = 0.83).

**Under OTR.** The ordering does not change. On the zero-shot head:
- energy reaches 0.942 at sequence level;
- gres under OTR reaches 0.921, so the gap to energy widens to −0.021 (p < 0.001);
- energy+gres under OTR reaches 0.940.

Sequence aggregation is thus a cheap, label-free gain that holds under both evaluations. It does not close the
leakage gap.

### 5.6 Which unknowns are hard?

**Per-label view.** Fig. 2 shows gres per unknown label. For 17 of the 25 labels (797 of 1,363 images), gres under
OTR falls below energy {label.n_gres_otr_below_energy, label.images_gres_otr_below_energy}. The collapse is
sharpest where the closest relatives left in the vocabulary are themselves known classes:
- **Assam/rhesus macaque** (105 images): 0.936 → 0.654. The remaining *Macaca* rows are the two known macaques.
- **Red muntjac** (20 images): 0.867 → 0.549. The remaining *Muntiacus* rows include the large-antlered and
  Roosevelt's muntjacs.
- **Hog badger** (6 images, one location): 0.910 → 0.468. The remaining mustelids include the known ferret badgers
  and yellow-throated marten.

**Why they fail.** These labels are also the hardest for vocabulary-free scores (energy 0.829, 0.736, 0.634). Even
with the full vocabulary, SpeciesNet already assigns 26–40% of their images to a known taxon
{label.*.top1_known}. With the full vocabulary, gres "solves" them only because SpeciesNet holds a row for exactly
these species. When the row is gone, the top-1 of every red muntjac and hog badger crop, and of 97% of macaque crops,
is a known class [src: F otr_top1], usually with near-certainty (Fig. 3: mass on the known rows 0.04–0.38 → 0.96–1.00).

**Where gres holds.** Unknowns whose genus and family are absent from the known set, such as thrushes, linsang and
bears, keep gres above 0.94 under OTR. In those cases the probe measures something real: the animal is far from
every known class in the global model's output space.

---

## Notes for the 14/12 consistency pass

- Done 10/12: "all 100" in 5.2 is now in `numbers_sec5.json` (`h1.*`). The generic-row counts in 5.4 and the known-class shares in 5.6 are in `figures/osr16/figures.json` (`otr_top1`).
- Done 10/12: the generic-row caveat is in Section 4.5 and Section 6.4.
- 5.4 explains the mid-level gain by murids, and 5.6 lists thrushes, linsang and bears. Both claims rest on
  `per_label` in `osr16_leakage.json`. Check the labels and numbers again after any change to the removal rule.
- The leakage-gap count is 216 = 27 scores × 4 levels × 2 aggregations (25 combinations + zero-shot gres + MCA gres).
