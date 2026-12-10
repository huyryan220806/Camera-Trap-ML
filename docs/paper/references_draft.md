# References for the paper draft

Status after the 10/12/2026 consistency pass:
- **verified**: title, authors, venue and year checked this session against the publisher page, arXiv, PMLR, CVF or the
  authors' page.
- **project**: already in `docs/reports/2026-11-28/references.tex`, used in the earlier report.
- **check**: not yet verified. After the 10/12 pass no entry is left in this state; the remaining caveats are
  noted in the status column.

Read every paper before citing it. The claims we attribute to each paper are in the last column.

| Key | Reference | Status | What we cite it for |
|---|---|---|---|
| gadot2024 | T. Gadot, Ș. Istrate, H. Kim, D. Morris, S. Beery, T. Birch, J. Ahumada. To crop or not to crop: Comparing whole-image and cropped classification on a large dataset of camera trap images. *IET Computer Vision* 18(8):1193–1208, 2024. doi:10.1049/cvi2.12318 | verified | SpeciesNet; EfficientNetV2-M; >65M training images incl. public repositories (the 65M figure is from the SpeciesNet model card; check that the paper says the same) |
| huo2025 | J. Huo, M. Muthivhi, T. L. van Zyl, F. Gustafsson. Nearest-Class Mean and Logits Agreement for Wildlife Open-Set Recognition. SACAIR 2025, Springer CCIS, pp. 316–329. doi:10.1007/978-3-032-11733-5_20. arXiv:2510.17338 | verified | wildlife OSR; BioCLIP 2 backbone; unknowns from other LILA species chosen to be visually similar |
| inoshita2026 | K. Inoshita, K. Hisayama, H. Sugeno, K. Nojiri. SatoyamaCT: A Multi-Axis Night-IR Camera-Trap Benchmark for Monitoring Crop-Damaging Wildlife in Japanese Agroforestry. arXiv:2609.30278, 2026 | verified | novel-species detection AUROC 0.93–0.96 together with domain shift and selective prediction |
| lang2024 | N. Lang, V. Snæbjarnarson, E. Cole, O. Mac Aodha, C. Igel, S. Belongie. From Coarse to Fine-Grained Open-Set Recognition. CVPR 2024, pp. 17804–17814. doi:10.1109/CVPR52733.2024.01686 | verified | fine-grained OSR; best score depends on semantic distance; iNat2021-OSR by taxonomic hops |
| openinsect2025 | Y. Chen, N. Lang, B. C. Schmidt, A. Jain, Y. Basset, S. Beery, M. Larrivée, D. Rolnick. Open-Insect: Benchmarking Open-Set Recognition of Novel Species in Biodiversity Monitoring. NeurIPS 2025 Datasets and Benchmarks. arXiv:2503.01691 | verified | novel-species OSR benchmark |
| bitterwolf2023 | J. Bitterwolf, M. Müller, M. Hein. In or Out? Fixing ImageNet Out-of-Distribution Detection Evaluation. ICML 2023, PMLR 202:2471–2506 | verified | OOD test sets contain ID objects, in some cases >50% |
| mayilvahanan2024 | P. Mayilvahanan, T. Wiedemer, E. Rusak, M. Bethge, W. Brendel. Does CLIP's Generalization Performance Mainly Stem from High Train-Test Similarity? ICLR 2024 | verified | train–test overlap as a possible source of apparent generalization (their answer: not mainly; cite neutrally) |
| norouzzadeh2018 | M. S. Norouzzadeh et al. Automatically identifying, counting, and describing wild animals in camera-trap images with deep learning. *PNAS* 115(25):E5716–E5725, 2018 | project | early per-dataset camera-trap classifiers |
| beery2018terra | S. Beery, G. Van Horn, P. Perona. Recognition in Terra Incognita. ECCV 2018 | project | poor transfer to new locations |
| dussert2026attention | G. Dussert et al. Paying attention to other animal detections improves camera trap classification models. *Methods Ecol. Evol.* 17:1248–1258, 2026. doi:10.1111/2041-210X.70260 | project | attention over detections; basis of the MCA head |
| gu2025bioclip2 | J. Gu et al. BioCLIP 2: Emergent Properties from Scaling Hierarchical Contrastive Learning. NeurIPS 2025. arXiv:2505.23883 | project | BioCLIP backbone (cite the BioCLIP 2.5 model card, doi:10.57967/hf/10131, as well) |
| simeoni2025dinov3 | O. Siméoni et al. DINOv3. arXiv:2508.10104, 2025 | project | DINOv3 backbone |
| swg2021 | SWG. Northern and Central Annamites Camera Traps 2.0. LILA BC, 2021 | project | data source |
| rajmohan2026 | P. P. Rajmohan, R. Sharma, Z. Amir, T. Bruce, B. W. Brook, D. Morris, M. S. Luskin et al. AI and computer vision for wildlife identification in camera trap images: Fine-tuning SpeciesNet outperforms local models for species classification. *Sci. Total Environ.* 1042:181926, 2026. doi:10.1016/j.scitotenv.2026.181926 | verified (PubMed; full author list truncated there, check before submission) | regional fine-tuning of SpeciesNet |
| ahumada2020 | J. A. Ahumada et al. Wildlife Insights: A Platform to Maximize the Potential of Camera Trap and Other Passive Sensor Wildlife Data for the Planet. *Environmental Conservation* 47(1):1–6, 2020 | verified (Cambridge, ADS; end page 6 not seen) | Wildlife Insights |
| koh2021wilds | P. W. Koh et al. WILDS: A Benchmark of in-the-Wild Distribution Shifts. ICML 2021, PMLR 139:5637–5664 | verified | distribution shift across camera locations (iWildCam) |
| scheirer2013 | W. J. Scheirer, A. de Rezende Rocha, A. Sapkota, T. E. Boult. Toward Open Set Recognition. *IEEE TPAMI* 35(7):1757–1772, 2013. doi:10.1109/TPAMI.2012.256 | verified | definition of OSR |
| hendrycks2017 | D. Hendrycks, K. Gimpel. A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. ICLR 2017 | verified | MSP |
| liu2020energy | W. Liu, X. Wang, J. Owens, Y. Li. Energy-based Out-of-distribution Detection. NeurIPS 2020 | verified | energy score |
| lee2018maha | K. Lee, K. Lee, H. Lee, J. Shin. A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks. NeurIPS 2018 | verified | Mahalanobis score |
| mueller2025maha | M. Müller, M. Hein. Mahalanobis++: Improving OOD Detection via Feature Normalization. ICML 2025. arXiv:2505.18032 | verified | Mahalanobis++ |
| sun2022knn | Y. Sun, Y. Ming, X. Zhu, Y. Li. Out-of-Distribution Detection with Deep Nearest Neighbors. ICML 2022, PMLR 162:20827–20840 | verified | kNN score |
| park2023nnguide | J. Park, Y. G. Jung, A. B. J. Teoh. Nearest Neighbor Guidance for Out-of-Distribution Detection. ICCV 2023, pp. 1686–1695 | verified | NNGuide |
| wang2022vim | H. Wang, Z. Li, L. Feng, W. Zhang. ViM: Out-of-Distribution with Virtual-logit Matching. CVPR 2022, pp. 4921–4930 | verified | ViM |
| vaze2022 | S. Vaze, K. Han, A. Vedaldi, A. Zisserman. Open-Set Recognition: A Good Closed-Set Classifier Is All You Need? ICLR 2022 | verified | closed-set accuracy predicts open-set performance |
| kapoor2023 | S. Kapoor, A. Narayanan. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9):100804, 2023. doi:10.1016/j.patter.2023.100804 | verified | leakage inflates reported performance |
| udandarao2024 | V. Udandarao et al. No "Zero-Shot" Without Exponential Data: Pretraining Concept Frequency Determines Multimodal Model Performance. NeurIPS 2024 | verified | zero-shot performance tied to concept frequency in pre-training |
| ming2022mcm | Y. Ming, Z. Cai, J. Gu, Y. Sun, W. Li, Y. Li. Delving into Out-of-Distribution Detection with Vision-Language Representations. NeurIPS 2022 | verified | zero-shot OOD against known class names (MCM) |
| fort2021 | S. Fort, J. Ren, B. Lakshminarayanan. Exploring the Limits of Out-of-Distribution Detection. NeurIPS 2021 | verified | adding outlier class names helps zero-shot OOD |
| dhamija2018 | A. R. Dhamija, M. Günther, T. E. Boult. Reducing Network Agnostophobia. NeurIPS 2018, pp. 9157–9168 | verified | OSCR metric (cite where Section 4 defines OSCR) |

Candidates from the outline that the draft does not cite yet: Traub et al. NeurIPS 2024 (AUGRC); Dussert et al.
RSEC 2025 (calibration on sequences, relevant to Section 4.6); WildMatch (arXiv:2311.01064); STREAMTRAP
(arXiv:2603.20509); Vyskočil & Picek (arXiv:2410.12769); Beery et al. iWildCam 2021 (arXiv:2105.03494).
