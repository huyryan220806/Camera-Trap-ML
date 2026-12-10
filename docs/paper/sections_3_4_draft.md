# Draft: Sections 3–4 and figure captions

Draft of 10/12/2026 for the paper outlined in [docs/plans/2026-12-08-open-set-paper-outline.md](../plans/2026-12-08-open-set-paper-outline.md).
Every number comes from one of these files; `[src: …]` tags mark the source and are removed before submission:
`data/processed/swg16_osr_v1_1/statistics.json` (OSR), `reports/osr16/PROTOCOL.json` (P),
`reports/osr16/osr16_test.json` (T), `reports/osr16/osr16_analysis.json` / `ANALYSIS.md` (A),
`reports/osr16/leakage/osr16_leakage.json` / `LEAKAGE.md` (L), `figures/osr16/figures.json` (F).

---

## 3 Data and Evaluation Protocol

### 3.1 Known classes: SWG-16

We build SWG-16 from the Northern and Central Annamites camera-trap collection (SWG, LILA BC). It holds 16 known
taxa from Vietnam's Annamite range: 14 species and 2 taxa labelled above species level, *Melogale* spp. (ferret
badgers; SWG does not separate *M. moschata* and *M. personata*) and the Annamite dark muntjac complex
(*Muntiacus rooseveltorum* / *M. truongsonensis*). We keep the two as a genus-level and a species-group class,
because the source annotations do not resolve them further [src: configs/split_swg16_v1.json]. Each taxon has exactly 600 images, split 420/90/90 into train/validation/test.
The cap is set by the rarest class, the Annamite striped rabbit (602 eligible images).
The split is by camera location, so no location, sequence or image appears in more than one split.
SWG registers two physical cameras under two location codes each. We merge each such pair into the training split.
The split assigns 621/133/134 locations to train/validation/test; the selected images come from 617/133/132 of
them, and the test split holds 1,440 known images [src: swg16_v1_1 manifest].
For the rabbit, validation and test images come from 18 and 15 locations, and no single location contributes more
than 25% of a split's rabbit images. All classifiers read crops cut from the ground-truth boxes.
An image's score is the mean over the crops carrying the image's label.

### 3.2 Unknown classes: SWG-OSR

The unknowns are images of 25 other SWG labels, drawn only from the 134 test locations and disjoint from SWG-16.
We take at most 150 images per label (300 for the coarse labels *unidentified murid* and *unidentified bird*),
1,363 images in total [src: OSR]. Each label gets one of three taxonomic levels relative to the known set:

| Level | Definition | Images | Labels | Locations |
|---|---|---:|---:|---:|
| near | shares a genus or family with a known taxon | 546 | 11 | 71 |
| mid | other mammal families | 438 | 9 | 86 |
| far | birds outside Galliformes | 379 | 5 | 70 |

Twelve ambiguous labels are excluded because they could hide a known taxon
(e.g. *unidentified muntjac*, *macaque not stump-tailed*, *unidentified squirrel*).
Several unknown labels are rare and come from few locations; for example, red muntjac has 20 images and
hog badger 6 [src: L per_label]. We therefore treat the level as the main unit of analysis and per-label numbers
as diagnostic. The unknown images serve only for evaluation; no threshold, hyper-parameter or score is chosen on them.

### 3.3 Protocol

All choices are made on the validation split, using known classes only:
- the inverse regularisation *C* of each linear probe (grid 10⁻⁴…1, by macro-F1);
- the softmax temperature of each head (validation NLL);
- the training epoch of the MCA head;
- the means and standard deviations used to z-score scores before combining them [src: P].

The test split and the unknown pool were then scored **once** under a locked protocol. The protocol binds the
evaluation script, crop list, feature files, MCA outputs and both manifests by SHA-256, and it pre-registers the
scores, aggregations and hypotheses [src: P]. The primary metric is AUROC between the 1,440 known test images and
the unknown images, both overall and per level. The 95% confidence intervals come from a paired location bootstrap:
4,000 draws, seed 43; in each draw the test locations are resampled with replacement and every image is weighted by
how many times its location was drawn [src: T].

Everything in Sections 5.3–5.5 is **post-hoc**: the vocabulary-coverage diagnostic, the per-label analysis and the
own-taxon-removal (OTR) evaluation. We designed these analyses after seeing the locked results, in which a score that
reads the global vocabulary outperformed every standard score. They are computed on the same test scores with the same
bootstrap draws, and nothing in them is selected on test. Before computing anything, the analysis scripts rebuild the
scores, check the validation choices against the protocol, and check that every point AUROC and confidence interval
reproduces the locked result.

---

## 4 Method

### 4.1 Classifier heads

We evaluate five 16-way heads on frozen features [src: P]:
1. **SpeciesNet zero-shot.** The 16 logits of SpeciesNet's global 2,498-way head that correspond to the known taxa;
   no training.
2. **SpeciesNet + MCA.** One Transformer block attends over the crops of the same image and refines the SpeciesNet
   embedding. The original 2,498-way head stays frozen, and the 16 target rows are read from it.
3. **SpeciesNet + linear.** Logistic regression on the 1,280-d SpeciesNet embedding.
4. **DINOv3 ViT-S/16 + linear.** Logistic regression on DINOv3 features.
5. **BioCLIP 2.5 ViT-H/14 + linear.** Logistic regression on BioCLIP 2.5 features.

Heads 4 and 5 have no species vocabulary of their own. They also serve as controls for possible exposure of
SpeciesNet to SWG images during pre-training.

### 4.2 Standard post-hoc scores

All scores are oriented so that higher means "known". On the temperature-scaled 16-way logits *z* we compute:
- **Output scores:** MSP, MaxLogit, Energy (log Σ exp z) and negative entropy.
- **Mahalanobis++:** minimum Mahalanobis distance to the class means of L2-normalised training features under a
  shared covariance.
- **kNN:** cosine similarity to the 10th nearest training feature.
- **NNGuide:** kNN similarity guided by energy.
- **ViM:** energy minus a scaled residual norm outside the principal subspace (dimension D/3).

None of these scores uses any class outside the 16 known taxa. We call them **vocabulary-free**.

### 4.3 Reading the global vocabulary: gres

Let *V* be the 2,498 classes of SpeciesNet's head and *K* ⊂ *V* the 16 rows of the known taxa. The **global residual**
is the log softmax mass that the global head places on the known rows:

  gres(x) = log Σ_{c∈K} p(c | x) = logsumexp_{c∈K} z_c(x) − logsumexp_{c∈V} z_c(x),

where *z* are SpeciesNet's 2,498 logits. gres is high when the global model believes the animal is one of the 16 known
taxa, and low when it puts its mass on any other class in its vocabulary. For MCA we compute gres from the refined
embedding through the frozen 2,498-way head. For the other three heads we use SpeciesNet's own gres, so every
"+gres" pipeline imports SpeciesNet's vocabulary, including the DINOv3 and BioCLIP pipelines. **Combinations**
"s+gres" add the z-scores of a base score *s* and of gres, with statistics from validation known crops. The
combinations are energy, MSP, kNN, Mahalanobis++ and ViM, each plus gres [src: P].

gres is not a new open-set method. It is a **leakage probe**: it can only separate an unknown animal from the known
set by assigning it to another class of the global vocabulary. Its success therefore measures how much of the
benchmark's "unknown" set the global model already knows.

### 4.4 Vocabulary-coverage diagnostic

For each unknown image we average SpeciesNet's 2,498-way softmax over the image's crops and take the top-1 class.
The image counts as **named** when its top-1 is one of the taxa that define its label and is not a known row:
- the species, for species-level labels;
- any taxon of the label's own rank, for group labels (e.g. family Muridae for *unidentified murid*, class Aves
  for *unidentified bird*, genus *Arborophila* or the bare Phasianidae row for *unidentified partridge*);
- *Macaca assamensis*, *M. mulatta* or the bare *Macaca* row for the ambiguous *Assam or rhesus macaque* label.

The full rule list is released with the code.

### 4.5 Own-taxon removal (OTR)

OTR asks how a vocabulary-reading score would do if the global model had never heard of each unknown animal.
Each unknown label *ℓ* has a **removal set** *R*_ℓ ⊂ *V* \ *K*:
- for a species-level label, every row in the genus of the species that name it;
- for a group label, every row inside its group.

Known rows are never removed. The resulting sets hold 1–8 rows for the other 22 labels, 37 for
*unidentified murid*, 86 for *unidentified partridge* (Phasianidae without the known silver pheasant) and 1,356 for
*unidentified bird* (all of Aves except the silver pheasant) [src: L removal_rows]. Under removal, the score of every
image, known or unknown, is recomputed with the softmax restricted to *V* \ *R*_ℓ:

  gres_ℓ(x) = logsumexp_{c∈K} z_c(x) − logsumexp_{c∈V∖R_ℓ} z_c(x),

and each combination becomes z(s) + z(gres_ℓ) with the original validation statistics.

**AUROC under OTR.** Let *U*_ℓ be the unknown images of label *ℓ*, *N* the known test images, and *L* the labels of
a level. Then

  AUROC_OTR(L) = Σ_{ℓ∈L} |U_ℓ| · AUROC(s_ℓ(N), s_ℓ(U_ℓ)) / Σ_{ℓ∈L} |U_ℓ|,

that is, the probability that a uniformly drawn (known, unknown) pair is ordered correctly when the pair is scored under
the unknown's removal set. For a vocabulary-free score *s*_ℓ = *s*, and the expression reduces to the ordinary pooled
AUROC. Vocabulary-free and vocabulary-reading scores are therefore compared on the same footing.

**Uncertainty.** We reuse the 4,000 location draws of the locked evaluation. In draw *b*, the per-label weighted
AUROC_ℓ^b is combined with weights equal to the bootstrap weight that the draw puts on *U*_ℓ. This reproduces the
pooled weighted Mann–Whitney statistic. Differences are paired over the same draws:
- full vocabulary minus OTR (the **leakage gap**);
- gres under OTR minus energy;
- each combination under OTR minus its base score.

The two-sided bootstrap p-value is 2·min(P(Δ≤0), P(Δ≥0)), Holm-adjusted within each family of comparisons
(216, 16 and 200 comparisons respectively) [src: L paired].

**Correctness checks.** Running the per-label path with an empty removal set reproduces the pooled AUROC and every
bootstrap value of the locked gres result. Unit tests check that the per-label combination equals the pooled weighted
AUROC on synthetic data, and that no removal set contains a known row.

**What OTR does not remove.** OTR deletes classes from the output layer, not knowledge from the backbone. The
embedding was still trained with the removed species and may separate them from the known set for that reason alone.
OTR also keeps SpeciesNet's generic rows ("blank", "mammal", "rodent", ...), which belong to no unknown's taxon.
After removal, many unknown crops fall onto these rows, which then act as a built-in reject class (Section 6.4).
OTR numbers are thus an optimistic estimate of performance on genuinely novel species, not a worst case.

### 4.6 Sequence aggregation

Camera traps fire in bursts. For sequence-level results, each image receives the mean image-level score over all images
sharing its `seq_id` in the pooled test and unknown set. No labels are used. The same location draws give the
confidence intervals.

---

## Figure captions

**Figure 1.** Standard evaluation vs own-taxon removal (OTR), image level, 95% location-bootstrap CIs.
(a) SpeciesNet zero-shot head by unknown level. Hollow markers: full 2,498-class vocabulary; filled markers: OTR.
Energy (diamonds) does not read the vocabulary and is unchanged. Under OTR, gres falls from 0.978 to 0.915 overall and
from 0.966 to 0.857 on near unknowns, below energy (0.932 and 0.903). energy+gres falls to 0.932, level with energy.
(b) Every head, all unknowns. Energy vs energy+gres, with gres taken from SpeciesNet. With the full vocabulary, DINOv3
and BioCLIP pipelines jump to 0.96, but under OTR they stay below SpeciesNet energy. [src: L results.image]

**Figure 2.** Per unknown label, SpeciesNet zero-shot head, image level; marker area ∝ number of unknown images.
(a) gres AUROC with the full vocabulary vs under OTR. (b) gres under OTR vs energy.
Colour gives the closest rank a label shares with a known taxon in SpeciesNet's taxonomy. The labels that collapse
are those whose nearest remaining relatives are known classes: Assam/rhesus macaque (0.936 → 0.654; genus *Macaca*),
red muntjac (0.867 → 0.549; genus *Muntiacus*) and hog badger (0.910 → 0.468; family Mustelidae).
Per-label AUROCs for rare labels (hog badger: 6 images from one location) are noisy. [src: L per_label, F relation]

**Figure 3.** Unknown crops that SpeciesNet names correctly with its full vocabulary but that OTR hands to a known class.
For each label we show the two crops (from different sequences) with the largest mass on the 16 known rows after
removal, among crops whose full-vocabulary top-1 lies in the label's own taxon. These examples are selected to
illustrate the mechanism, not drawn at random. Below each crop: SpeciesNet's top-1 with the full vocabulary, the
top-1 after removal, and the softmax mass on the known rows before and after. [src: F fig3]

---

## Notes for the 14/12 consistency pass

- Done 10/12: mid = **86** locations (v1_1 `statistics.json`); the outline's section 4.3 is fixed.
- Done 10/12: the outline's "70.4% when counted strictly at species level" could not be reproduced from
  `osr16_analysis.json` (species labels only: 80.2%; group labels counted as not named: 33.2%). It appears in no paper
  draft and is struck from the outline. The paper uses 83.5% (named) and 86.1% (same genus or group) [src: A].
- Section 3.1 gives both location counts: 621/133/134 assigned, 617/133/132 with selected images (v1_1 manifest).
  Open: the team decides whether to keep both or only one.
- Done 10/12: the group-label wording in Section 3.1 now follows `configs/split_swg16_v1.json`
  (`allowed_review_taxonomy`).
