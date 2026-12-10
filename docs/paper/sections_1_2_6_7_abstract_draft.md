# Draft: Title, Abstract, Sections 1, 2, 6, 7

Draft of 10/12/2026. Numbers carry the same `{key}` tags as Section 5 (keys in [numbers_sec5.json](numbers_sec5.json));
`[src: …]` tags use the codes of [sections_3_4_draft.md](sections_3_4_draft.md), plus `V` =
`reports/osr16/vocab/REVIEW.md`. Citation keys `[key]` are listed with their check status in
[references_draft.md](references_draft.md). All tags are removed before submission.

---

## Title

**Does the Global Model Already Know the Unknowns? Vocabulary Leakage in Open-Set Camera-Trap Recognition**

## Abstract

Regional camera-trap projects increasingly adapt a global species classifier to a short list of local taxa, and they
must reject animals that fall outside that list. Open-set benchmarks usually take their unknowns from other species of
the same collection. We show that such an evaluation can end up measuring the global model's vocabulary instead of its
open-set ability. We build SWG-16, 16 Annamite taxa split by camera location, with 1,363 unknown images at three
taxonomic distances. On this benchmark, SpeciesNet's 2,498-class head names the unknown animal in 83.5% of unknown
images {cov.named}. A score that only reads this vocabulary, the softmax mass left on the 16 known classes, reaches
AUROC 0.978 {std.sn_zs.image.gres.all}. That is above every standard post-hoc score on five classifier heads (best:
energy, 0.932 {std.sn_zs.image.energy.all}). Added to the best score of weak DINOv3 and BioCLIP 2.5 probes, it lifts
them from 0.73–0.76 to 0.96 {full.dino_lin.image.knn+gres.all, full.bio_lin.image.maha+++gres.all}.
We propose own-taxon removal (OTR): each unknown is scored with its own genus or group deleted from the vocabulary,
using a pairwise AUROC that equals the ordinary AUROC for scores that do not read the vocabulary. Under OTR the
vocabulary score falls to 0.915 {otr.sn_zs.image.gres.all} (near unknowns: 0.966 → 0.857), significantly below energy,
and adding it to energy no longer helps (0.932). It collapses on unknowns whose closest remaining relatives are known
classes. Averaging scores over a camera-trap sequence gives a small, consistent gain under both evaluations. We
recommend reporting OTR next to the standard AUROC whenever the classifier's vocabulary is larger than the known set.

**Keywords:** camera traps, open-set recognition, out-of-distribution detection, evaluation leakage, SpeciesNet

---

## 1 Introduction

Camera traps produce millions of images, and species classifiers are now a routine part of the review pipeline
[norouzzadeh2018, beery2018terra]. A growing share of projects no longer trains its own model. Instead it starts from a
global classifier such as SpeciesNet [gadot2024], which covers about 2,500 labels, and keeps or fine-tunes the outputs
for a regional species list [rajmohan2026]. Such a regional model meets animals that are not on its list: rare species,
species outside the survey's focus, or taxa that the annotators label only coarsely. These images must be flagged
rather than forced into a known class. This is open-set recognition (OSR) [scheirer2013], and post-hoc scores such as
MSP, energy, Mahalanobis distance or kNN similarity are the usual tools [hendrycks2017, liu2020energy, sun2022knn].

**How OSR is evaluated on camera traps.** OSR benchmarks for camera traps take the unknowns from other species of the
same collection, chosen to be visually similar or taxonomically close [huo2025, inoshita2026]. This mirrors the
practice in fine-grained OSR [lang2024, openinsect2025]. It leaves one question open: does the classifier already know
the "unknown" species? A regional head built on a global model inherits the global vocabulary. If that vocabulary
holds a row for the unknown animal, a score can reject it simply by noticing that the global model prefers another
class. This is not wrong in deployment. A species the global model knows is a *known unknown* for the regional list,
and using that knowledge is legitimate. But it says nothing about the case OSR is meant to cover, an animal that no
model has a name for. A benchmark that mixes the two cases rewards vocabulary coverage and reports it as open-set
ability. The same concern has been raised for ImageNet OOD test sets that contain in-distribution objects
[bitterwolf2023] and, more broadly, for evaluations whose test data overlap the pre-training data
[mayilvahanan2024, kapoor2023].

**This paper.** We measure this effect on a regional camera-trap benchmark and propose a protocol that controls it.
We work with 16 taxa from Vietnam's Annamite range and with unknowns drawn from 25 other labels of the same collection.
SpeciesNet names the unknown animal in 83.5% of the unknown images {cov.named}. A score that only reads SpeciesNet's
vocabulary beats every standard score, and the advantage is largest exactly where SpeciesNet names the animal.
Removing each unknown's own taxon from the vocabulary removes the advantage.

**Contributions.**
1. **Benchmark.** SWG-16 and SWG-OSR: 16 known taxa × 600 images, split by camera location, and 1,363 unknown images
   from the test locations, grouped into near, mid and far levels by taxonomic distance (Section 3). The test split
   was scored once under a locked protocol.
2. **A leakage diagnostic.** We measure how much of the unknown set the global vocabulary covers, and use the global
   residual (gres), the log softmax mass on the known rows, as a probe for it (Sections 4.3–4.4). gres reaches AUROC
   0.978 {std.sn_zs.image.gres.all} against 0.932 for the best vocabulary-free score
   {std.sn_zs.image.energy.all}; on the unknowns SpeciesNet names it reaches 0.989, on the rest 0.921
   {cov.named.gres, cov.not_named.gres}.
3. **Own-taxon removal (OTR).** A leakage-controlled evaluation in which each unknown label is scored with its own
   genus or group removed from the vocabulary. Its AUROC is defined over (known, unknown) pairs, reduces to the
   ordinary AUROC for vocabulary-free scores, and comes with a paired location bootstrap (Section 4.5).
4. **Findings under OTR.** gres falls to 0.915 {otr.sn_zs.image.gres.all} and is significantly below energy overall
   and on near and far unknowns {pair.gres_vs_energy.sn_zs.image.*}. Combining gres with energy only ties energy. gres
   collapses where the nearest remaining relatives are known classes (red muntjac 0.549, hog badger 0.468,
   Assam/rhesus macaque 0.654). Sequence averaging adds 0.004–0.015 AUROC under both evaluations {seqgain.*}
   (Section 5).

We release the splits, the removal sets and the evaluation code.

## 2 Related Work

**Global models for camera traps.** Deep classifiers for camera-trap images were first trained per dataset
[norouzzadeh2018] and were found to transfer poorly to new locations [beery2018terra, koh2021wilds]. Large global
classifiers now cover thousands of taxa. SpeciesNet, the classifier behind Wildlife Insights [ahumada2020], is an
EfficientNetV2-M trained on more than 65 million images with a 2,498-row output that mixes species, higher taxa and
non-animal rows such as "blank" [gadot2024]. Regional fine-tuning of SpeciesNet outperforms local models
[rajmohan2026], and attention over the other detections of an image further improves classification
[dussert2026attention]; our MCA head follows that idea. Biology foundation models such as BioCLIP 2 [gu2025bioclip2]
and general self-supervised models such as DINOv3 [simeoni2025dinov3] provide alternative backbones. All this work
evaluates closed-set accuracy on the regional list. It does not ask how the regional model treats animals outside
the list.

**Post-hoc and fine-grained OSR.** Post-hoc scores separate known from unknown inputs without retraining: output scores
such as MSP [hendrycks2017] and energy [liu2020energy]; feature scores such as Mahalanobis distance [lee2018maha],
Mahalanobis++ [mueller2025maha], kNN [sun2022knn], NNGuide [park2023nnguide]; and hybrids such as ViM [wang2022vim].
A good closed-set classifier is itself a strong open-set baseline [vaze2022]. Fine-grained OSR, where unknowns are close
relatives of the known classes, is harder, and the best score depends on the semantic distance between known and
unknown classes [lang2024]. Open-Insect benchmarks the discovery of novel insect species [openinsect2025]. For
camera traps, Huo et al. [huo2025] combine nearest-class-mean distances with the classifier's softmax on a BioCLIP 2
backbone, with unknowns chosen from other LILA species. SatoyamaCT [inoshita2026] evaluates novel-species detection
together with domain shift and selective prediction, with AUROC 0.93–0.96. Neither study checks whether its
backbone's pre-training or vocabulary already covers its unknown species, splits unknowns by taxonomic distance to the
known set, or aggregates scores over sequences. We follow Lang et al. in reporting results by taxonomic distance, and
we add a test of whether the backbone already knows the unknowns.

**Leakage in evaluation.** Leakage between training and evaluation data inflates reported performance across many
fields [kapoor2023]. Bitterwolf et al. [bitterwolf2023] found that widely used ImageNet OOD test sets contain
in-distribution objects, in some cases in more than half of the images, and built a cleaned test set. For models
pre-trained on web-scale data, overlap between pre-training and test data has been studied as a possible source of
apparent generalization [mayilvahanan2024], and zero-shot performance has been linked to how often a concept appears in
pre-training data [udandarao2024]. Zero-shot OOD detection with vision-language models scores images against the
names of the known classes [ming2022mcm], and adding names of candidate outlier classes is known to help
[fort2021]. Our setting is the classifier counterpart of the latter: the global head already contains names for most
outlier classes. To our knowledge, the effect of this vocabulary on open-set evaluation in camera-trap or fine-grained
recognition has not been measured, and no protocol exists to remove it.

---

## 6 Discussion

### 6.1 Known unknowns and novel species

Our results separate two tasks that the standard evaluation merges. The first is rejecting animals that are not on the
regional list but that the global model knows: a *known unknown*. Here, reading the global vocabulary is legitimate and
very effective. With the full vocabulary, gres rejects such animals far better than any vocabulary-free score,
FPR at 95% TPR drops from 0.466 to 0.138 {std.sn_zs.image.energy/gres.fpr95}, and a practitioner should use it. The
second task is flagging a species that no model in the pipeline has a name for. A vocabulary score cannot claim
credit for this task when the evaluation species are in the vocabulary. OTR approximates this second task, and under
OTR the vocabulary score loses its advantage (Section 5.4).

The two tasks fail in different places. The unknowns that defeat gres under OTR are close relatives of a known taxon:
a macaque next to two known macaques, a muntjac next to two known muntjacs, a mustelid next to known ferret badgers and
a known marten. These are the cases where a regional survey is most likely to meet an unlisted species. They are also
the cases a benchmark should weight most.

### 6.2 Recommendations

For open-set evaluation with a classifier whose vocabulary is larger than the known set, we recommend:
1. Report vocabulary coverage: the share of unknown images whose top-1 class over the full vocabulary names the
   unknown animal (Section 4.4).
2. Report standard AUROC and AUROC under OTR side by side, by taxonomic level. A score that does not read the
   vocabulary has the same value under both, so the comparison costs nothing for those scores.
3. State which deployment case the result supports: known unknowns (full vocabulary) or novel species (OTR).
4. Treat OTR as an upper bound for novel species, not an estimate (Section 6.4).

Sequence averaging is a separate, cheap improvement. It needs no labels, raises AUROC in 67 of 68 locked comparisons
{seqgain.n_positive}, and keeps its effect under OTR. It does not close the leakage gap.

### 6.3 Exposure of SpeciesNet to SWG images

Vocabulary leakage is distinct from image leakage. SpeciesNet's training data include images from public repositories
[gadot2024], and SWG is public on LILA, so SpeciesNet may have been trained on some of our test images or their
neighbours. This would inflate its closed-set accuracy and its vocabulary-free scores as well. The DINOv3 and BioCLIP
heads serve as partial controls: they reach 0.748 and 0.740 closed-set accuracy against 0.927 for the SpeciesNet slice
(Table 2). We cannot separate how much of that gap comes from SWG exposure and how much from SpeciesNet's camera-trap
training in general. OTR does not address image leakage, and our SpeciesNet numbers should be read with this caveat.

A related negative result: BioCLIP 2.5 used zero-shot through text prompts, with a vocabulary of 2,495 names that
mirrors SpeciesNet's, reaches only 0.484 accuracy on the 16 known taxa of the validation split
[src: V]. We therefore did not lock a BioCLIP version of gres for the test split. A text vocabulary is only useful as
an open-set signal if the model can also name the known classes.

### 6.4 Limitations

- **OTR is lenient, for two reasons.** It removes classes from the output layer, not knowledge from the backbone, whose
  features were still trained on the removed species. In addition, OTR never removes SpeciesNet's generic rows
  ("blank", "mammal", "rodent"), and after removal many unknown crops fall onto them: "mammal" is the top-1 for 206 of
  the 303 murid crops [src: F otr_top1]. These rows act as a built-in reject class, so the OTR numbers are an
  optimistic estimate for novel species.
- **Coarse labels.** *Unidentified murid* and *unidentified bird* are coarse labels that may hold many species. The
  bird label's removal set is all of Aves except the known silver pheasant (1,356 rows), much larger than for any other
  label.
- **Few locations for rare labels.** Red muntjac has 20 images and hog badger 6 from one location. Per-label AUROCs
  are diagnostic; the level is the unit of analysis.
- **Post-hoc analysis.** OTR and the coverage diagnostic were designed after the locked results. They use the same
  scores and bootstrap draws and select nothing on test (Section 3.3), but they were not pre-registered.
- **Scope.** All results use ground-truth boxes rather than detector output, one collection from one region, and one
  global vocabulary. We expect the effect to be at least as large for other regions whose unknown species are common in
  global training data, but we have not tested this.

## 7 Conclusion

A global camera-trap classifier adapted to a regional species list carries its whole vocabulary into the regional
task. On SWG-16, that vocabulary names most of the benchmark's unknown animals, and a score that only reads it
outperforms every standard open-set score. The advantage disappears once each unknown's own taxon is removed: under
own-taxon removal the vocabulary score falls below energy, and it fails on the unknowns that matter most in the field,
close relatives of the known taxa. Vocabulary scores are a good tool for rejecting species the global model knows, but
they are not evidence of open-set ability. We recommend that open-set results on camera traps report vocabulary
coverage and OTR alongside the standard AUROC, and we release SWG-16, SWG-OSR and the OTR code to make this easy.

---

## Notes for the 14/12 consistency pass

- Done 10/12: Section 5.2 now gives the same two numbers as the abstract (0.725 → 0.959, 0.764 → 0.961).
- Section 1 claims "We release the splits, the removal sets and the evaluation code". Confirm with the team before
  submission, and anonymise the repository link if the venue is double-blind.
- Section 6.3 quotes SpeciesNet's training data from Gadot et al. and the SpeciesNet model card. Re-read the paper
  before submission and quote it exactly.
- Done 10/12: all 30 citations in [references_draft.md](references_draft.md) are verified (bibliographic data).
  Reading each paper to confirm what we attribute to it is still to do.
- Done 10/12: Section 4.5 now points to the generic-row limitation in Section 6.4.
- The abstract is about 230 words. Check the venue's limit.
