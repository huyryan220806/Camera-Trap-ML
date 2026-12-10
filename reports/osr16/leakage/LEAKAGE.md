# SWG-16 open-set under vocabulary-leakage control (own-taxon removal, OTR)

Post-hoc on the once-scored test (reports/osr16/osr16_test.json). For every unknown label, the SpeciesNet rows of its genus / group are removed from the vocabulary (never a known row) and every vocabulary-dependent score (gres and +gres) is recomputed; scores that do not read the vocabulary are unchanged. AUROC = mean over (known, unknown) pairs, each scored under its unknown's removal. 95% CI: 4000 paired location draws (seed 43).

Rows removed per label: asiatic_black_bear 5, assam_or_rhesus_macaque 8, bamboo_rat 4, black_giant_squirrel 3, blue_whistling_thrush 3, chevrotain 8, grey_peacock_pheasant 4, hog_badger 2, large_indian_civet 3, leopard_cat 3, malayan_porcupine 7, northern_treeshrew 7, orange_headed_thrush 4, pallass_squirrel 5, pangolin 4, red_junglefowl 4, red_muntjac 7, red_shanked_douc 1, scaly_thrush 3, siberian_thrush 4, spotted_linsang 2, sun_bear 1, unidentified_bird 1356, unidentified_murid 37, unidentified_partridge 86.

## Main table (image level)

Best vocabulary-free score per head (chosen by the all-level AUROC on this table, for display only), then the vocabulary-dependent scores before (full vocabulary) and after OTR.

| Model | Score | Vocab | All | Near | Mid | Far |
|---|---|---|---|---|---|---|
| SpeciesNet zero-shot | energy (best free) | no | 0.932 [0.917, 0.945] | 0.903 [0.881, 0.922] | 0.920 [0.902, 0.935] | 0.987 [0.981, 0.992] |
| SpeciesNet zero-shot | gres, full vocab | yes | 0.978 | 0.966 | 0.982 | 0.989 |
| SpeciesNet zero-shot | **gres, OTR** | yes | 0.915 [0.895, 0.932] | 0.857 [0.819, 0.890] | 0.953 [0.940, 0.963] | 0.955 [0.941, 0.966] |
| SpeciesNet zero-shot | energy+gres, full vocab | yes | 0.973 | 0.958 | 0.979 | 0.990 |
| SpeciesNet zero-shot | **energy+gres, OTR** | yes | 0.932 [0.917, 0.946] | 0.895 [0.871, 0.917] | 0.948 [0.934, 0.959] | 0.969 [0.958, 0.977] |
| SpeciesNet + MCA | energy (best free) | no | 0.928 [0.912, 0.941] | 0.896 [0.871, 0.917] | 0.915 [0.898, 0.931] | 0.987 [0.982, 0.993] |
| SpeciesNet + MCA | gres, full vocab | yes | 0.981 | 0.970 | 0.986 | 0.991 |
| SpeciesNet + MCA | **gres, OTR** | yes | 0.918 [0.898, 0.936] | 0.858 [0.816, 0.894] | 0.954 [0.942, 0.964] | 0.964 [0.951, 0.973] |
| SpeciesNet + MCA | energy+gres, full vocab | yes | 0.976 | 0.960 | 0.983 | 0.991 |
| SpeciesNet + MCA | **energy+gres, OTR** | yes | 0.935 [0.919, 0.948] | 0.897 [0.870, 0.919] | 0.947 [0.934, 0.959] | 0.975 [0.965, 0.982] |
| SpeciesNet + linear | vim (best free) | no | 0.910 [0.892, 0.927] | 0.884 [0.853, 0.909] | 0.889 [0.863, 0.911] | 0.974 [0.964, 0.983] |
| SpeciesNet + linear | energy+gres, full vocab | yes | 0.970 | 0.952 | 0.975 | 0.989 |
| SpeciesNet + linear | **energy+gres, OTR** | yes | 0.914 [0.895, 0.929] | 0.859 [0.829, 0.886] | 0.941 [0.927, 0.954] | 0.960 [0.947, 0.969] |
| SpeciesNet + linear | vim+gres, full vocab | yes | 0.969 | 0.950 | 0.975 | 0.990 |
| SpeciesNet + linear | **vim+gres, OTR** | yes | 0.929 [0.912, 0.945] | 0.884 [0.851, 0.911] | 0.946 [0.929, 0.959] | 0.976 [0.967, 0.983] |
| DINOv3 + linear | knn (best free) | no | 0.725 [0.681, 0.763] | 0.716 [0.644, 0.783] | 0.584 [0.541, 0.625] | 0.900 [0.869, 0.925] |
| DINOv3 + linear | energy+gres, full vocab | yes | 0.964 | 0.941 | 0.975 | 0.987 |
| DINOv3 + linear | **energy+gres, OTR** | yes | 0.857 [0.831, 0.881] | 0.754 [0.702, 0.800] | 0.923 [0.907, 0.939] | 0.928 [0.905, 0.946] |
| DINOv3 + linear | knn+gres, full vocab | yes | 0.959 | 0.938 | 0.963 | 0.985 |
| DINOv3 + linear | **knn+gres, OTR** | yes | 0.879 [0.851, 0.903] | 0.814 [0.762, 0.859] | 0.890 [0.866, 0.910] | 0.958 [0.941, 0.970] |
| BioCLIP 2.5 + linear | maha++ (best free) | no | 0.764 [0.731, 0.795] | 0.714 [0.672, 0.756] | 0.682 [0.644, 0.717] | 0.930 [0.913, 0.945] |
| BioCLIP 2.5 + linear | energy+gres, full vocab | yes | 0.962 | 0.933 | 0.976 | 0.989 |
| BioCLIP 2.5 + linear | **energy+gres, OTR** | yes | 0.867 [0.842, 0.890] | 0.758 [0.708, 0.799] | 0.933 [0.918, 0.947] | 0.947 [0.929, 0.961] |
| BioCLIP 2.5 + linear | maha+++gres, full vocab | yes | 0.961 | 0.938 | 0.968 | 0.987 |
| BioCLIP 2.5 + linear | **maha+++gres, OTR** | yes | 0.884 [0.859, 0.908] | 0.808 [0.757, 0.850] | 0.913 [0.894, 0.929] | 0.962 [0.950, 0.972] |

## Main table (sequence level)

Best vocabulary-free score per head (chosen by the all-level AUROC on this table, for display only), then the vocabulary-dependent scores before (full vocabulary) and after OTR.

| Model | Score | Vocab | All | Near | Mid | Far |
|---|---|---|---|---|---|---|
| SpeciesNet zero-shot | energy (best free) | no | 0.942 [0.928, 0.954] | 0.916 [0.895, 0.935] | 0.931 [0.915, 0.946] | 0.990 [0.986, 0.995] |
| SpeciesNet zero-shot | gres, full vocab | yes | 0.982 | 0.973 | 0.985 | 0.992 |
| SpeciesNet zero-shot | **gres, OTR** | yes | 0.921 [0.900, 0.938] | 0.863 [0.825, 0.895] | 0.958 [0.945, 0.968] | 0.960 [0.944, 0.973] |
| SpeciesNet zero-shot | energy+gres, full vocab | yes | 0.979 | 0.967 | 0.982 | 0.993 |
| SpeciesNet zero-shot | **energy+gres, OTR** | yes | 0.940 [0.925, 0.953] | 0.904 [0.879, 0.925] | 0.955 [0.942, 0.966] | 0.975 [0.964, 0.983] |
| SpeciesNet + MCA | energy (best free) | no | 0.937 [0.922, 0.949] | 0.908 [0.884, 0.929] | 0.926 [0.909, 0.941] | 0.990 [0.985, 0.995] |
| SpeciesNet + MCA | gres, full vocab | yes | 0.985 | 0.977 | 0.988 | 0.993 |
| SpeciesNet + MCA | **gres, OTR** | yes | 0.924 [0.904, 0.941] | 0.866 [0.826, 0.899] | 0.958 [0.946, 0.968] | 0.968 [0.954, 0.979] |
| SpeciesNet + MCA | energy+gres, full vocab | yes | 0.981 | 0.969 | 0.985 | 0.994 |
| SpeciesNet + MCA | **energy+gres, OTR** | yes | 0.942 [0.926, 0.954] | 0.906 [0.879, 0.928] | 0.954 [0.940, 0.965] | 0.979 [0.969, 0.986] |
| SpeciesNet + linear | vim (best free) | no | 0.922 [0.904, 0.938] | 0.899 [0.868, 0.924] | 0.900 [0.875, 0.923] | 0.982 [0.972, 0.989] |
| SpeciesNet + linear | energy+gres, full vocab | yes | 0.976 | 0.963 | 0.980 | 0.993 |
| SpeciesNet + linear | **energy+gres, OTR** | yes | 0.923 [0.905, 0.939] | 0.870 [0.840, 0.896] | 0.950 [0.936, 0.963] | 0.967 [0.954, 0.977] |
| SpeciesNet + linear | vim+gres, full vocab | yes | 0.976 | 0.964 | 0.978 | 0.993 |
| SpeciesNet + linear | **vim+gres, OTR** | yes | 0.937 [0.920, 0.953] | 0.895 [0.863, 0.922] | 0.953 [0.937, 0.966] | 0.981 [0.972, 0.988] |
| DINOv3 + linear | knn (best free) | no | 0.735 [0.691, 0.774] | 0.728 [0.654, 0.797] | 0.591 [0.546, 0.635] | 0.910 [0.878, 0.935] |
| DINOv3 + linear | energy+gres, full vocab | yes | 0.973 | 0.955 | 0.980 | 0.991 |
| DINOv3 + linear | **energy+gres, OTR** | yes | 0.867 [0.840, 0.890] | 0.765 [0.711, 0.813] | 0.935 [0.918, 0.950] | 0.936 [0.913, 0.953] |
| DINOv3 + linear | knn+gres, full vocab | yes | 0.968 | 0.952 | 0.971 | 0.989 |
| DINOv3 + linear | **knn+gres, OTR** | yes | 0.890 [0.862, 0.914] | 0.827 [0.774, 0.872] | 0.903 [0.879, 0.924] | 0.965 [0.948, 0.977] |
| BioCLIP 2.5 + linear | maha++ (best free) | no | 0.776 [0.743, 0.808] | 0.728 [0.684, 0.772] | 0.693 [0.653, 0.729] | 0.941 [0.925, 0.955] |
| BioCLIP 2.5 + linear | energy+gres, full vocab | yes | 0.971 | 0.948 | 0.981 | 0.992 |
| BioCLIP 2.5 + linear | **energy+gres, OTR** | yes | 0.878 [0.852, 0.900] | 0.769 [0.718, 0.813] | 0.945 [0.931, 0.958] | 0.955 [0.937, 0.969] |
| BioCLIP 2.5 + linear | maha+++gres, full vocab | yes | 0.969 | 0.951 | 0.974 | 0.990 |
| BioCLIP 2.5 + linear | **maha+++gres, OTR** | yes | 0.894 [0.868, 0.917] | 0.818 [0.767, 0.862] | 0.924 [0.905, 0.940] | 0.968 [0.954, 0.978] |

## OTR - full vocabulary (the leakage gap) (216 tests, Holm within family)

| Agg | Head | Comparison | Level | Delta | 95% CI | p Holm |
|---|---|---|---|---|---|---|
| image | sn_zs | gres | all | -0.0624 | [-0.0768, -0.0498] | <3e-04 |
| image | sn_zs | gres | near | -0.1087 | [-0.1390, -0.0826] | <3e-04 |
| image | sn_zs | gres | mid | -0.0292 | [-0.0367, -0.0228] | <3e-04 |
| image | sn_zs | gres | far | -0.0341 | [-0.0463, -0.0249] | <3e-04 |
| image | sn_zs | msp+gres | all | -0.0472 | [-0.0553, -0.0401] | <3e-04 |
| image | sn_zs | msp+gres | near | -0.0687 | [-0.0814, -0.0574] | <3e-04 |
| image | sn_zs | msp+gres | mid | -0.0367 | [-0.0442, -0.0302] | <3e-04 |
| image | sn_zs | msp+gres | far | -0.0285 | [-0.0382, -0.0214] | <3e-04 |
| image | sn_zs | energy+gres | all | -0.0409 | [-0.0492, -0.0338] | <3e-04 |
| image | sn_zs | energy+gres | near | -0.0622 | [-0.0753, -0.0509] | <3e-04 |
| image | sn_zs | energy+gres | mid | -0.0312 | [-0.0388, -0.0246] | <3e-04 |
| image | sn_zs | energy+gres | far | -0.0216 | [-0.0304, -0.0149] | <3e-04 |
| image | sn_zs | knn+gres | all | -0.0493 | [-0.0595, -0.0407] | <3e-04 |
| image | sn_zs | knn+gres | near | -0.0719 | [-0.0889, -0.0576] | <3e-04 |
| image | sn_zs | knn+gres | mid | -0.0455 | [-0.0559, -0.0365] | <3e-04 |
| image | sn_zs | knn+gres | far | -0.0213 | [-0.0307, -0.0143] | <3e-04 |
| image | sn_zs | maha+++gres | all | -0.0506 | [-0.0614, -0.0412] | <3e-04 |
| image | sn_zs | maha+++gres | near | -0.0758 | [-0.0948, -0.0599] | <3e-04 |
| image | sn_zs | maha+++gres | mid | -0.0484 | [-0.0595, -0.0386] | <3e-04 |
| image | sn_zs | maha+++gres | far | -0.0170 | [-0.0250, -0.0112] | <3e-04 |
| image | sn_zs | vim+gres | all | -0.0345 | [-0.0428, -0.0274] | <3e-04 |
| image | sn_zs | vim+gres | near | -0.0524 | [-0.0664, -0.0401] | <3e-04 |
| image | sn_zs | vim+gres | mid | -0.0314 | [-0.0398, -0.0244] | <3e-04 |
| image | sn_zs | vim+gres | far | -0.0125 | [-0.0189, -0.0078] | <3e-04 |
| image | sn_mca | gres | all | -0.0625 | [-0.0782, -0.0490] | <3e-04 |
| image | sn_mca | gres | near | -0.1122 | [-0.1459, -0.0836] | <3e-04 |
| image | sn_mca | gres | mid | -0.0313 | [-0.0396, -0.0244] | <3e-04 |
| image | sn_mca | gres | far | -0.0270 | [-0.0381, -0.0193] | <3e-04 |
| image | sn_mca | msp+gres | all | -0.0545 | [-0.0644, -0.0458] | <3e-04 |
| image | sn_mca | msp+gres | near | -0.0812 | [-0.0982, -0.0666] | <3e-04 |
| image | sn_mca | msp+gres | mid | -0.0458 | [-0.0550, -0.0377] | <3e-04 |
| image | sn_mca | msp+gres | far | -0.0261 | [-0.0360, -0.0190] | <3e-04 |
| image | sn_mca | energy+gres | all | -0.0411 | [-0.0498, -0.0338] | <3e-04 |
| image | sn_mca | energy+gres | near | -0.0629 | [-0.0773, -0.0507] | <3e-04 |
| image | sn_mca | energy+gres | mid | -0.0350 | [-0.0439, -0.0277] | <3e-04 |
| image | sn_mca | energy+gres | far | -0.0168 | [-0.0247, -0.0113] | <3e-04 |
| image | sn_mca | knn+gres | all | -0.0507 | [-0.0614, -0.0417] | <3e-04 |
| image | sn_mca | knn+gres | near | -0.0707 | [-0.0888, -0.0556] | <3e-04 |
| image | sn_mca | knn+gres | mid | -0.0543 | [-0.0675, -0.0432] | <3e-04 |
| image | sn_mca | knn+gres | far | -0.0176 | [-0.0258, -0.0115] | <3e-04 |
| image | sn_mca | maha+++gres | all | -0.0526 | [-0.0641, -0.0427] | <3e-04 |
| image | sn_mca | maha+++gres | near | -0.0727 | [-0.0924, -0.0563] | <3e-04 |
| image | sn_mca | maha+++gres | mid | -0.0607 | [-0.0754, -0.0481] | <3e-04 |
| image | sn_mca | maha+++gres | far | -0.0145 | [-0.0218, -0.0092] | <3e-04 |
| image | sn_mca | vim+gres | all | -0.0361 | [-0.0447, -0.0286] | <3e-04 |
| image | sn_mca | vim+gres | near | -0.0517 | [-0.0664, -0.0389] | <3e-04 |
| image | sn_mca | vim+gres | mid | -0.0390 | [-0.0493, -0.0304] | <3e-04 |
| image | sn_mca | vim+gres | far | -0.0102 | [-0.0157, -0.0063] | <3e-04 |
| image | sn_lin | msp+gres | all | -0.0606 | [-0.0714, -0.0508] | <3e-04 |
| image | sn_lin | msp+gres | near | -0.0932 | [-0.1115, -0.0772] | <3e-04 |
| image | sn_lin | msp+gres | mid | -0.0427 | [-0.0510, -0.0353] | <3e-04 |
| image | sn_lin | msp+gres | far | -0.0342 | [-0.0464, -0.0255] | <3e-04 |
| image | sn_lin | energy+gres | all | -0.0562 | [-0.0669, -0.0466] | <3e-04 |
| image | sn_lin | energy+gres | near | -0.0925 | [-0.1115, -0.0761] | <3e-04 |
| image | sn_lin | energy+gres | mid | -0.0339 | [-0.0416, -0.0270] | <3e-04 |
| image | sn_lin | energy+gres | far | -0.0295 | [-0.0408, -0.0209] | <3e-04 |
| image | sn_lin | knn+gres | all | -0.0493 | [-0.0595, -0.0407] | <3e-04 |
| image | sn_lin | knn+gres | near | -0.0719 | [-0.0889, -0.0576] | <3e-04 |
| image | sn_lin | knn+gres | mid | -0.0455 | [-0.0559, -0.0365] | <3e-04 |
| image | sn_lin | knn+gres | far | -0.0213 | [-0.0307, -0.0143] | <3e-04 |
| image | sn_lin | maha+++gres | all | -0.0506 | [-0.0614, -0.0412] | <3e-04 |
| image | sn_lin | maha+++gres | near | -0.0758 | [-0.0948, -0.0599] | <3e-04 |
| image | sn_lin | maha+++gres | mid | -0.0484 | [-0.0595, -0.0386] | <3e-04 |
| image | sn_lin | maha+++gres | far | -0.0170 | [-0.0250, -0.0112] | <3e-04 |
| image | sn_lin | vim+gres | all | -0.0397 | [-0.0490, -0.0313] | <3e-04 |
| image | sn_lin | vim+gres | near | -0.0664 | [-0.0844, -0.0507] | <3e-04 |
| image | sn_lin | vim+gres | mid | -0.0288 | [-0.0362, -0.0224] | <3e-04 |
| image | sn_lin | vim+gres | far | -0.0140 | [-0.0209, -0.0089] | <3e-04 |
| image | dino_lin | msp+gres | all | -0.1188 | [-0.1357, -0.1037] | <3e-04 |
| image | dino_lin | msp+gres | near | -0.1831 | [-0.2194, -0.1550] | <3e-04 |
| image | dino_lin | msp+gres | mid | -0.0711 | [-0.0842, -0.0591] | <3e-04 |
| image | dino_lin | msp+gres | far | -0.0813 | [-0.1109, -0.0579] | <3e-04 |
| image | dino_lin | energy+gres | all | -0.1075 | [-0.1274, -0.0898] | <3e-04 |
| image | dino_lin | energy+gres | near | -0.1866 | [-0.2309, -0.1505] | <3e-04 |
| image | dino_lin | energy+gres | mid | -0.0510 | [-0.0632, -0.0406] | <3e-04 |
| image | dino_lin | energy+gres | far | -0.0587 | [-0.0808, -0.0416] | <3e-04 |
| image | dino_lin | knn+gres | all | -0.0808 | [-0.0985, -0.0649] | <3e-04 |
| image | dino_lin | knn+gres | near | -0.1240 | [-0.1624, -0.0926] | <3e-04 |
| image | dino_lin | knn+gres | mid | -0.0738 | [-0.0907, -0.0592] | <3e-04 |
| image | dino_lin | knn+gres | far | -0.0266 | [-0.0389, -0.0173] | <3e-04 |
| image | dino_lin | maha+++gres | all | -0.0778 | [-0.0941, -0.0636] | <3e-04 |
| image | dino_lin | maha+++gres | near | -0.1196 | [-0.1519, -0.0924] | <3e-04 |
| image | dino_lin | maha+++gres | mid | -0.0669 | [-0.0825, -0.0536] | <3e-04 |
| image | dino_lin | maha+++gres | far | -0.0303 | [-0.0442, -0.0203] | <3e-04 |
| image | dino_lin | vim+gres | all | -0.1020 | [-0.1215, -0.0845] | <3e-04 |
| image | dino_lin | vim+gres | near | -0.1784 | [-0.2219, -0.1431] | <3e-04 |
| image | dino_lin | vim+gres | mid | -0.0509 | [-0.0632, -0.0403] | <3e-04 |
| image | dino_lin | vim+gres | far | -0.0509 | [-0.0707, -0.0362] | <3e-04 |
| image | bio_lin | msp+gres | all | -0.1083 | [-0.1251, -0.0930] | <3e-04 |
| image | bio_lin | msp+gres | near | -0.1839 | [-0.2161, -0.1571] | <3e-04 |
| image | bio_lin | msp+gres | mid | -0.0567 | [-0.0675, -0.0471] | <3e-04 |
| image | bio_lin | msp+gres | far | -0.0591 | [-0.0837, -0.0403] | <3e-04 |
| image | bio_lin | energy+gres | all | -0.0953 | [-0.1123, -0.0794] | <3e-04 |
| image | bio_lin | energy+gres | near | -0.1749 | [-0.2100, -0.1456] | <3e-04 |
| image | bio_lin | energy+gres | mid | -0.0427 | [-0.0515, -0.0346] | <3e-04 |
| image | bio_lin | energy+gres | far | -0.0412 | [-0.0575, -0.0286] | <3e-04 |
| image | bio_lin | knn+gres | all | -0.0699 | [-0.0877, -0.0545] | <3e-04 |
| image | bio_lin | knn+gres | near | -0.1046 | [-0.1429, -0.0713] | <3e-04 |
| image | bio_lin | knn+gres | mid | -0.0717 | [-0.0881, -0.0573] | <3e-04 |
| image | bio_lin | knn+gres | far | -0.0180 | [-0.0282, -0.0111] | <3e-04 |
| image | bio_lin | maha+++gres | all | -0.0768 | [-0.0938, -0.0617] | <3e-04 |
| image | bio_lin | maha+++gres | near | -0.1304 | [-0.1654, -0.1005] | <3e-04 |
| image | bio_lin | maha+++gres | mid | -0.0553 | [-0.0675, -0.0444] | <3e-04 |
| image | bio_lin | maha+++gres | far | -0.0243 | [-0.0346, -0.0168] | <3e-04 |
| image | bio_lin | vim+gres | all | -0.0893 | [-0.1061, -0.0735] | <3e-04 |
| image | bio_lin | vim+gres | near | -0.1642 | [-0.2005, -0.1344] | <3e-04 |
| image | bio_lin | vim+gres | mid | -0.0426 | [-0.0514, -0.0346] | <3e-04 |
| image | bio_lin | vim+gres | far | -0.0353 | [-0.0493, -0.0247] | <3e-04 |
| sequence | sn_zs | gres | all | -0.0613 | [-0.0763, -0.0482] | <3e-04 |
| sequence | sn_zs | gres | near | -0.1096 | [-0.1403, -0.0829] | <3e-04 |
| sequence | sn_zs | gres | mid | -0.0270 | [-0.0351, -0.0202] | <3e-04 |
| sequence | sn_zs | gres | far | -0.0314 | [-0.0448, -0.0215] | <3e-04 |
| sequence | sn_zs | msp+gres | all | -0.0448 | [-0.0536, -0.0374] | <3e-04 |
| sequence | sn_zs | msp+gres | near | -0.0678 | [-0.0807, -0.0556] | <3e-04 |
| sequence | sn_zs | msp+gres | mid | -0.0342 | [-0.0426, -0.0271] | <3e-04 |
| sequence | sn_zs | msp+gres | far | -0.0240 | [-0.0336, -0.0169] | <3e-04 |
| sequence | sn_zs | energy+gres | all | -0.0391 | [-0.0483, -0.0313] | <3e-04 |
| sequence | sn_zs | energy+gres | near | -0.0630 | [-0.0788, -0.0497] | <3e-04 |
| sequence | sn_zs | energy+gres | mid | -0.0274 | [-0.0355, -0.0207] | <3e-04 |
| sequence | sn_zs | energy+gres | far | -0.0182 | [-0.0262, -0.0121] | <3e-04 |
| sequence | sn_zs | knn+gres | all | -0.0478 | [-0.0590, -0.0383] | <3e-04 |
| sequence | sn_zs | knn+gres | near | -0.0730 | [-0.0929, -0.0566] | <3e-04 |
| sequence | sn_zs | knn+gres | mid | -0.0416 | [-0.0523, -0.0324] | <3e-04 |
| sequence | sn_zs | knn+gres | far | -0.0187 | [-0.0273, -0.0124] | <3e-04 |
| sequence | sn_zs | maha+++gres | all | -0.0505 | [-0.0628, -0.0398] | <3e-04 |
| sequence | sn_zs | maha+++gres | near | -0.0797 | [-0.1035, -0.0601] | <3e-04 |
| sequence | sn_zs | maha+++gres | mid | -0.0446 | [-0.0559, -0.0346] | <3e-04 |
| sequence | sn_zs | maha+++gres | far | -0.0151 | [-0.0226, -0.0097] | <3e-04 |
| sequence | sn_zs | vim+gres | all | -0.0342 | [-0.0435, -0.0261] | <3e-04 |
| sequence | sn_zs | vim+gres | near | -0.0551 | [-0.0717, -0.0404] | <3e-04 |
| sequence | sn_zs | vim+gres | mid | -0.0284 | [-0.0372, -0.0212] | <3e-04 |
| sequence | sn_zs | vim+gres | far | -0.0109 | [-0.0168, -0.0065] | <3e-04 |
| sequence | sn_mca | gres | all | -0.0609 | [-0.0766, -0.0471] | <3e-04 |
| sequence | sn_mca | gres | near | -0.1112 | [-0.1442, -0.0820] | <3e-04 |
| sequence | sn_mca | gres | mid | -0.0296 | [-0.0383, -0.0224] | <3e-04 |
| sequence | sn_mca | gres | far | -0.0246 | [-0.0362, -0.0163] | <3e-04 |
| sequence | sn_mca | msp+gres | all | -0.0518 | [-0.0619, -0.0429] | <3e-04 |
| sequence | sn_mca | msp+gres | near | -0.0781 | [-0.0950, -0.0638] | <3e-04 |
| sequence | sn_mca | msp+gres | mid | -0.0442 | [-0.0543, -0.0355] | <3e-04 |
| sequence | sn_mca | msp+gres | far | -0.0226 | [-0.0327, -0.0155] | <3e-04 |
| sequence | sn_mca | energy+gres | all | -0.0397 | [-0.0494, -0.0318] | <3e-04 |
| sequence | sn_mca | energy+gres | near | -0.0637 | [-0.0810, -0.0494] | <3e-04 |
| sequence | sn_mca | energy+gres | mid | -0.0314 | [-0.0404, -0.0241] | <3e-04 |
| sequence | sn_mca | energy+gres | far | -0.0149 | [-0.0216, -0.0099] | <3e-04 |
| sequence | sn_mca | knn+gres | all | -0.0495 | [-0.0612, -0.0397] | <3e-04 |
| sequence | sn_mca | knn+gres | near | -0.0724 | [-0.0937, -0.0552] | <3e-04 |
| sequence | sn_mca | knn+gres | mid | -0.0502 | [-0.0636, -0.0392] | <3e-04 |
| sequence | sn_mca | knn+gres | far | -0.0157 | [-0.0230, -0.0103] | <3e-04 |
| sequence | sn_mca | maha+++gres | all | -0.0522 | [-0.0651, -0.0412] | <3e-04 |
| sequence | sn_mca | maha+++gres | near | -0.0756 | [-0.0998, -0.0562] | <3e-04 |
| sequence | sn_mca | maha+++gres | mid | -0.0570 | [-0.0718, -0.0443] | <3e-04 |
| sequence | sn_mca | maha+++gres | far | -0.0129 | [-0.0194, -0.0083] | <3e-04 |
| sequence | sn_mca | vim+gres | all | -0.0360 | [-0.0457, -0.0277] | <3e-04 |
| sequence | sn_mca | vim+gres | near | -0.0548 | [-0.0721, -0.0396] | <3e-04 |
| sequence | sn_mca | vim+gres | mid | -0.0357 | [-0.0459, -0.0271] | <3e-04 |
| sequence | sn_mca | vim+gres | far | -0.0091 | [-0.0141, -0.0054] | <3e-04 |
| sequence | sn_lin | msp+gres | all | -0.0582 | [-0.0691, -0.0484] | <3e-04 |
| sequence | sn_lin | msp+gres | near | -0.0907 | [-0.1081, -0.0754] | <3e-04 |
| sequence | sn_lin | msp+gres | mid | -0.0416 | [-0.0511, -0.0335] | <3e-04 |
| sequence | sn_lin | msp+gres | far | -0.0304 | [-0.0428, -0.0217] | <3e-04 |
| sequence | sn_lin | energy+gres | all | -0.0535 | [-0.0652, -0.0430] | <3e-04 |
| sequence | sn_lin | energy+gres | near | -0.0923 | [-0.1134, -0.0741] | <3e-04 |
| sequence | sn_lin | energy+gres | mid | -0.0291 | [-0.0375, -0.0222] | <3e-04 |
| sequence | sn_lin | energy+gres | far | -0.0257 | [-0.0365, -0.0178] | <3e-04 |
| sequence | sn_lin | knn+gres | all | -0.0478 | [-0.0590, -0.0383] | <3e-04 |
| sequence | sn_lin | knn+gres | near | -0.0730 | [-0.0929, -0.0566] | <3e-04 |
| sequence | sn_lin | knn+gres | mid | -0.0416 | [-0.0523, -0.0324] | <3e-04 |
| sequence | sn_lin | knn+gres | far | -0.0187 | [-0.0273, -0.0124] | <3e-04 |
| sequence | sn_lin | maha+++gres | all | -0.0505 | [-0.0628, -0.0398] | <3e-04 |
| sequence | sn_lin | maha+++gres | near | -0.0797 | [-0.1035, -0.0601] | <3e-04 |
| sequence | sn_lin | maha+++gres | mid | -0.0446 | [-0.0559, -0.0346] | <3e-04 |
| sequence | sn_lin | maha+++gres | far | -0.0151 | [-0.0226, -0.0097] | <3e-04 |
| sequence | sn_lin | vim+gres | all | -0.0390 | [-0.0495, -0.0297] | <3e-04 |
| sequence | sn_lin | vim+gres | near | -0.0689 | [-0.0894, -0.0508] | <3e-04 |
| sequence | sn_lin | vim+gres | mid | -0.0253 | [-0.0329, -0.0189] | <3e-04 |
| sequence | sn_lin | vim+gres | far | -0.0119 | [-0.0182, -0.0074] | <3e-04 |
| sequence | dino_lin | msp+gres | all | -0.1149 | [-0.1335, -0.0985] | <3e-04 |
| sequence | dino_lin | msp+gres | near | -0.1839 | [-0.2257, -0.1509] | <3e-04 |
| sequence | dino_lin | msp+gres | mid | -0.0632 | [-0.0769, -0.0512] | <3e-04 |
| sequence | dino_lin | msp+gres | far | -0.0753 | [-0.1033, -0.0545] | <3e-04 |
| sequence | dino_lin | energy+gres | all | -0.1063 | [-0.1281, -0.0868] | <3e-04 |
| sequence | dino_lin | energy+gres | near | -0.1907 | [-0.2395, -0.1494] | <3e-04 |
| sequence | dino_lin | energy+gres | mid | -0.0455 | [-0.0584, -0.0347] | <3e-04 |
| sequence | dino_lin | energy+gres | far | -0.0547 | [-0.0754, -0.0397] | <3e-04 |
| sequence | dino_lin | knn+gres | all | -0.0786 | [-0.0979, -0.0613] | <3e-04 |
| sequence | dino_lin | knn+gres | near | -0.1256 | [-0.1686, -0.0901] | <3e-04 |
| sequence | dino_lin | knn+gres | mid | -0.0675 | [-0.0854, -0.0525] | <3e-04 |
| sequence | dino_lin | knn+gres | far | -0.0236 | [-0.0355, -0.0150] | <3e-04 |
| sequence | dino_lin | maha+++gres | all | -0.0748 | [-0.0927, -0.0593] | <3e-04 |
| sequence | dino_lin | maha+++gres | near | -0.1191 | [-0.1542, -0.0890] | <3e-04 |
| sequence | dino_lin | maha+++gres | mid | -0.0607 | [-0.0778, -0.0468] | <3e-04 |
| sequence | dino_lin | maha+++gres | far | -0.0273 | [-0.0406, -0.0179] | <3e-04 |
| sequence | dino_lin | vim+gres | all | -0.1010 | [-0.1229, -0.0817] | <3e-04 |
| sequence | dino_lin | vim+gres | near | -0.1827 | [-0.2311, -0.1419] | <3e-04 |
| sequence | dino_lin | vim+gres | mid | -0.0456 | [-0.0586, -0.0347] | <3e-04 |
| sequence | dino_lin | vim+gres | far | -0.0473 | [-0.0658, -0.0343] | <3e-04 |
| sequence | bio_lin | msp+gres | all | -0.1062 | [-0.1248, -0.0893] | <3e-04 |
| sequence | bio_lin | msp+gres | near | -0.1890 | [-0.2259, -0.1580] | <3e-04 |
| sequence | bio_lin | msp+gres | mid | -0.0494 | [-0.0602, -0.0398] | <3e-04 |
| sequence | bio_lin | msp+gres | far | -0.0525 | [-0.0754, -0.0360] | <3e-04 |
| sequence | bio_lin | energy+gres | all | -0.0931 | [-0.1122, -0.0758] | <3e-04 |
| sequence | bio_lin | energy+gres | near | -0.1787 | [-0.2193, -0.1448] | <3e-04 |
| sequence | bio_lin | energy+gres | mid | -0.0353 | [-0.0446, -0.0273] | <3e-04 |
| sequence | bio_lin | energy+gres | far | -0.0366 | [-0.0523, -0.0251] | <3e-04 |
| sequence | bio_lin | knn+gres | all | -0.0678 | [-0.0867, -0.0510] | <3e-04 |
| sequence | bio_lin | knn+gres | near | -0.1064 | [-0.1476, -0.0700] | <3e-04 |
| sequence | bio_lin | knn+gres | mid | -0.0648 | [-0.0813, -0.0510] | <3e-04 |
| sequence | bio_lin | knn+gres | far | -0.0156 | [-0.0258, -0.0087] | <3e-04 |
| sequence | bio_lin | maha+++gres | all | -0.0754 | [-0.0946, -0.0586] | <3e-04 |
| sequence | bio_lin | maha+++gres | near | -0.1330 | [-0.1730, -0.0988] | <3e-04 |
| sequence | bio_lin | maha+++gres | mid | -0.0495 | [-0.0623, -0.0388] | <3e-04 |
| sequence | bio_lin | maha+++gres | far | -0.0223 | [-0.0321, -0.0152] | <3e-04 |
| sequence | bio_lin | vim+gres | all | -0.0878 | [-0.1069, -0.0704] | <3e-04 |
| sequence | bio_lin | vim+gres | near | -0.1688 | [-0.2105, -0.1342] | <3e-04 |
| sequence | bio_lin | vim+gres | mid | -0.0358 | [-0.0451, -0.0278] | <3e-04 |
| sequence | bio_lin | vim+gres | far | -0.0314 | [-0.0448, -0.0217] | <3e-04 |

## gres under OTR - SpeciesNet zero-shot energy (16 tests, Holm within family)

| Agg | Head | Comparison | Level | Delta | 95% CI | p Holm |
|---|---|---|---|---|---|---|
| image | sn_zs | sn_zs gres (OTR) - sn_zs energy | all | -0.0166 | [-0.0275, -0.0067] | 0.002 |
| image | sn_zs | sn_zs gres (OTR) - sn_zs energy | near | -0.0461 | [-0.0690, -0.0253] | <3e-04 |
| image | sn_zs | sn_zs gres (OTR) - sn_zs energy | mid | +0.0329 | [+0.0229, +0.0436] | <3e-04 |
| image | sn_zs | sn_zs gres (OTR) - sn_zs energy | far | -0.0314 | [-0.0452, -0.0210] | <3e-04 |
| image | sn_mca | sn_mca gres (OTR) - sn_zs energy | all | -0.0134 | [-0.0256, -0.0024] | 0.018 |
| image | sn_mca | sn_mca gres (OTR) - sn_zs energy | near | -0.0452 | [-0.0728, -0.0212] | <3e-04 |
| image | sn_mca | sn_mca gres (OTR) - sn_zs energy | mid | +0.0344 | [+0.0247, +0.0449] | <3e-04 |
| image | sn_mca | sn_mca gres (OTR) - sn_zs energy | far | -0.0227 | [-0.0346, -0.0137] | <3e-04 |
| sequence | sn_zs | sn_zs gres (OTR) - sn_zs energy | all | -0.0213 | [-0.0320, -0.0113] | <3e-04 |
| sequence | sn_zs | sn_zs gres (OTR) - sn_zs energy | near | -0.0534 | [-0.0763, -0.0324] | <3e-04 |
| sequence | sn_zs | sn_zs gres (OTR) - sn_zs energy | mid | +0.0264 | [+0.0178, +0.0357] | <3e-04 |
| sequence | sn_zs | sn_zs gres (OTR) - sn_zs energy | far | -0.0301 | [-0.0447, -0.0190] | <3e-04 |
| sequence | sn_mca | sn_mca gres (OTR) - sn_zs energy | all | -0.0179 | [-0.0296, -0.0074] | 0.002 |
| sequence | sn_mca | sn_mca gres (OTR) - sn_zs energy | near | -0.0509 | [-0.0771, -0.0275] | <3e-04 |
| sequence | sn_mca | sn_mca gres (OTR) - sn_zs energy | mid | +0.0268 | [+0.0184, +0.0358] | <3e-04 |
| sequence | sn_mca | sn_mca gres (OTR) - sn_zs energy | far | -0.0220 | [-0.0347, -0.0125] | <3e-04 |

## score+gres under OTR - score alone (200 tests, Holm within family)

| Agg | Head | Comparison | Level | Delta | 95% CI | p Holm |
|---|---|---|---|---|---|---|
| image | sn_zs | msp+gres (OTR) - msp | all | +0.0357 | [+0.0250, +0.0492] | <3e-04 |
| image | sn_zs | msp+gres (OTR) - msp | near | +0.0427 | [+0.0198, +0.0734] | <3e-04 |
| image | sn_zs | msp+gres (OTR) - msp | mid | +0.0477 | [+0.0386, +0.0573] | <3e-04 |
| image | sn_zs | msp+gres (OTR) - msp | far | +0.0116 | [+0.0020, +0.0204] | 0.325 |
| image | sn_zs | energy+gres (OTR) - energy | all | +0.0007 | [-0.0046, +0.0059] | 1.000 |
| image | sn_zs | energy+gres (OTR) - energy | near | -0.0080 | [-0.0160, -0.0000] | 0.800 |
| image | sn_zs | energy+gres (OTR) - energy | mid | +0.0277 | [+0.0202, +0.0361] | <3e-04 |
| image | sn_zs | energy+gres (OTR) - energy | far | -0.0181 | [-0.0278, -0.0108] | <3e-04 |
| image | sn_zs | knn+gres (OTR) - knn | all | +0.0561 | [+0.0433, +0.0701] | <3e-04 |
| image | sn_zs | knn+gres (OTR) - knn | near | +0.0215 | [+0.0025, +0.0421] | 0.468 |
| image | sn_zs | knn+gres (OTR) - knn | mid | +0.1358 | [+0.1130, +0.1603] | <3e-04 |
| image | sn_zs | knn+gres (OTR) - knn | far | +0.0139 | [+0.0020, +0.0258] | 0.473 |
| image | sn_zs | maha+++gres (OTR) - maha++ | all | +0.0803 | [+0.0650, +0.0972] | <3e-04 |
| image | sn_zs | maha+++gres (OTR) - maha++ | near | +0.0459 | [+0.0231, +0.0673] | <3e-04 |
| image | sn_zs | maha+++gres (OTR) - maha++ | mid | +0.1677 | [+0.1393, +0.1985] | <3e-04 |
| image | sn_zs | maha+++gres (OTR) - maha++ | far | +0.0289 | [+0.0130, +0.0479] | <3e-04 |
| image | sn_zs | vim+gres (OTR) - vim | all | +0.0142 | [+0.0052, +0.0231] | 0.054 |
| image | sn_zs | vim+gres (OTR) - vim | near | -0.0121 | [-0.0221, -0.0032] | 0.174 |
| image | sn_zs | vim+gres (OTR) - vim | mid | +0.0572 | [+0.0416, +0.0738] | <3e-04 |
| image | sn_zs | vim+gres (OTR) - vim | far | +0.0022 | [-0.0058, +0.0103] | 1.000 |
| image | sn_mca | msp+gres (OTR) - msp | all | +0.0463 | [+0.0341, +0.0620] | <3e-04 |
| image | sn_mca | msp+gres (OTR) - msp | near | +0.0552 | [+0.0291, +0.0903] | <3e-04 |
| image | sn_mca | msp+gres (OTR) - msp | mid | +0.0557 | [+0.0468, +0.0653] | <3e-04 |
| image | sn_mca | msp+gres (OTR) - msp | far | +0.0227 | [+0.0132, +0.0318] | <3e-04 |
| image | sn_mca | energy+gres (OTR) - energy | all | +0.0072 | [+0.0019, +0.0128] | 0.170 |
| image | sn_mca | energy+gres (OTR) - energy | near | +0.0011 | [-0.0083, +0.0118] | 1.000 |
| image | sn_mca | energy+gres (OTR) - energy | mid | +0.0320 | [+0.0248, +0.0399] | <3e-04 |
| image | sn_mca | energy+gres (OTR) - energy | far | -0.0128 | [-0.0204, -0.0069] | <3e-04 |
| image | sn_mca | knn+gres (OTR) - knn | all | +0.0546 | [+0.0427, +0.0677] | <3e-04 |
| image | sn_mca | knn+gres (OTR) - knn | near | +0.0283 | [+0.0089, +0.0498] | 0.038 |
| image | sn_mca | knn+gres (OTR) - knn | mid | +0.1224 | [+0.1024, +0.1439] | <3e-04 |
| image | sn_mca | knn+gres (OTR) - knn | far | +0.0141 | [+0.0040, +0.0243] | 0.153 |
| image | sn_mca | maha+++gres (OTR) - maha++ | all | +0.0773 | [+0.0627, +0.0933] | <3e-04 |
| image | sn_mca | maha+++gres (OTR) - maha++ | near | +0.0506 | [+0.0273, +0.0726] | <3e-04 |
| image | sn_mca | maha+++gres (OTR) - maha++ | mid | +0.1532 | [+0.1274, +0.1798] | <3e-04 |
| image | sn_mca | maha+++gres (OTR) - maha++ | far | +0.0280 | [+0.0138, +0.0454] | <3e-04 |
| image | sn_mca | vim+gres (OTR) - vim | all | +0.0159 | [+0.0079, +0.0242] | <3e-04 |
| image | sn_mca | vim+gres (OTR) - vim | near | -0.0066 | [-0.0165, +0.0023] | 1.000 |
| image | sn_mca | vim+gres (OTR) - vim | mid | +0.0548 | [+0.0404, +0.0697] | <3e-04 |
| image | sn_mca | vim+gres (OTR) - vim | far | +0.0035 | [-0.0037, +0.0111] | 1.000 |
| image | sn_lin | msp+gres (OTR) - msp | all | +0.0653 | [+0.0496, +0.0857] | <3e-04 |
| image | sn_lin | msp+gres (OTR) - msp | near | +0.0825 | [+0.0486, +0.1253] | <3e-04 |
| image | sn_lin | msp+gres (OTR) - msp | mid | +0.0760 | [+0.0636, +0.0893] | <3e-04 |
| image | sn_lin | msp+gres (OTR) - msp | far | +0.0281 | [+0.0167, +0.0389] | <3e-04 |
| image | sn_lin | energy+gres (OTR) - energy | all | +0.0535 | [+0.0390, +0.0719] | <3e-04 |
| image | sn_lin | energy+gres (OTR) - energy | near | +0.0681 | [+0.0381, +0.1071] | <3e-04 |
| image | sn_lin | energy+gres (OTR) - energy | mid | +0.0676 | [+0.0551, +0.0809] | <3e-04 |
| image | sn_lin | energy+gres (OTR) - energy | far | +0.0161 | [+0.0052, +0.0268] | 0.038 |
| image | sn_lin | knn+gres (OTR) - knn | all | +0.0561 | [+0.0433, +0.0701] | <3e-04 |
| image | sn_lin | knn+gres (OTR) - knn | near | +0.0215 | [+0.0025, +0.0421] | 0.468 |
| image | sn_lin | knn+gres (OTR) - knn | mid | +0.1358 | [+0.1130, +0.1603] | <3e-04 |
| image | sn_lin | knn+gres (OTR) - knn | far | +0.0139 | [+0.0020, +0.0258] | 0.473 |
| image | sn_lin | maha+++gres (OTR) - maha++ | all | +0.0803 | [+0.0650, +0.0972] | <3e-04 |
| image | sn_lin | maha+++gres (OTR) - maha++ | near | +0.0459 | [+0.0231, +0.0673] | <3e-04 |
| image | sn_lin | maha+++gres (OTR) - maha++ | mid | +0.1677 | [+0.1393, +0.1985] | <3e-04 |
| image | sn_lin | maha+++gres (OTR) - maha++ | far | +0.0289 | [+0.0130, +0.0479] | <3e-04 |
| image | sn_lin | vim+gres (OTR) - vim | all | +0.0190 | [+0.0097, +0.0283] | <3e-04 |
| image | sn_lin | vim+gres (OTR) - vim | near | +0.0004 | [-0.0142, +0.0149] | 1.000 |
| image | sn_lin | vim+gres (OTR) - vim | mid | +0.0571 | [+0.0421, +0.0722] | <3e-04 |
| image | sn_lin | vim+gres (OTR) - vim | far | +0.0015 | [-0.0070, +0.0102] | 1.000 |
| image | dino_lin | msp+gres (OTR) - msp | all | +0.2492 | [+0.2172, +0.2819] | <3e-04 |
| image | dino_lin | msp+gres (OTR) - msp | near | +0.1979 | [+0.1491, +0.2404] | <3e-04 |
| image | dino_lin | msp+gres (OTR) - msp | mid | +0.2602 | [+0.2329, +0.2883] | <3e-04 |
| image | dino_lin | msp+gres (OTR) - msp | far | +0.3104 | [+0.2475, +0.3670] | <3e-04 |
| image | dino_lin | energy+gres (OTR) - energy | all | +0.2348 | [+0.2059, +0.2639] | <3e-04 |
| image | dino_lin | energy+gres (OTR) - energy | near | +0.1925 | [+0.1452, +0.2354] | <3e-04 |
| image | dino_lin | energy+gres (OTR) - energy | mid | +0.2383 | [+0.2110, +0.2648] | <3e-04 |
| image | dino_lin | energy+gres (OTR) - energy | far | +0.2916 | [+0.2408, +0.3350] | <3e-04 |
| image | dino_lin | knn+gres (OTR) - knn | all | +0.1539 | [+0.1253, +0.1877] | <3e-04 |
| image | dino_lin | knn+gres (OTR) - knn | near | +0.0988 | [+0.0465, +0.1674] | <3e-04 |
| image | dino_lin | knn+gres (OTR) - knn | mid | +0.3055 | [+0.2726, +0.3390] | <3e-04 |
| image | dino_lin | knn+gres (OTR) - knn | far | +0.0583 | [+0.0413, +0.0796] | <3e-04 |
| image | dino_lin | maha+++gres (OTR) - maha++ | all | +0.1648 | [+0.1394, +0.1934] | <3e-04 |
| image | dino_lin | maha+++gres (OTR) - maha++ | near | +0.1083 | [+0.0678, +0.1587] | <3e-04 |
| image | dino_lin | maha+++gres (OTR) - maha++ | mid | +0.3047 | [+0.2698, +0.3404] | <3e-04 |
| image | dino_lin | maha+++gres (OTR) - maha++ | far | +0.0846 | [+0.0650, +0.1089] | <3e-04 |
| image | dino_lin | vim+gres (OTR) - vim | all | +0.2124 | [+0.1863, +0.2391] | <3e-04 |
| image | dino_lin | vim+gres (OTR) - vim | near | +0.1810 | [+0.1346, +0.2253] | <3e-04 |
| image | dino_lin | vim+gres (OTR) - vim | mid | +0.2294 | [+0.2038, +0.2551] | <3e-04 |
| image | dino_lin | vim+gres (OTR) - vim | far | +0.2380 | [+0.1943, +0.2749] | <3e-04 |
| image | bio_lin | msp+gres (OTR) - msp | all | +0.2130 | [+0.1878, +0.2387] | <3e-04 |
| image | bio_lin | msp+gres (OTR) - msp | near | +0.2068 | [+0.1560, +0.2552] | <3e-04 |
| image | bio_lin | msp+gres (OTR) - msp | mid | +0.2216 | [+0.1971, +0.2458] | <3e-04 |
| image | bio_lin | msp+gres (OTR) - msp | far | +0.2119 | [+0.1760, +0.2470] | <3e-04 |
| image | bio_lin | energy+gres (OTR) - energy | all | +0.1918 | [+0.1671, +0.2178] | <3e-04 |
| image | bio_lin | energy+gres (OTR) - energy | near | +0.1858 | [+0.1399, +0.2342] | <3e-04 |
| image | bio_lin | energy+gres (OTR) - energy | mid | +0.2128 | [+0.1865, +0.2400] | <3e-04 |
| image | bio_lin | energy+gres (OTR) - energy | far | +0.1762 | [+0.1466, +0.2058] | <3e-04 |
| image | bio_lin | knn+gres (OTR) - knn | all | +0.1409 | [+0.1195, +0.1649] | <3e-04 |
| image | bio_lin | knn+gres (OTR) - knn | near | +0.0513 | [+0.0303, +0.0724] | <3e-04 |
| image | bio_lin | knn+gres (OTR) - knn | mid | +0.3120 | [+0.2727, +0.3548] | <3e-04 |
| image | bio_lin | knn+gres (OTR) - knn | far | +0.0723 | [+0.0498, +0.0941] | <3e-04 |
| image | bio_lin | maha+++gres (OTR) - maha++ | all | +0.1209 | [+0.1005, +0.1428] | <3e-04 |
| image | bio_lin | maha+++gres (OTR) - maha++ | near | +0.0940 | [+0.0618, +0.1313] | <3e-04 |
| image | bio_lin | maha+++gres (OTR) - maha++ | mid | +0.2310 | [+0.2027, +0.2603] | <3e-04 |
| image | bio_lin | maha+++gres (OTR) - maha++ | far | +0.0324 | [+0.0197, +0.0444] | <3e-04 |
| image | bio_lin | vim+gres (OTR) - vim | all | +0.1618 | [+0.1375, +0.1880] | <3e-04 |
| image | bio_lin | vim+gres (OTR) - vim | near | +0.1693 | [+0.1242, +0.2197] | <3e-04 |
| image | bio_lin | vim+gres (OTR) - vim | mid | +0.2113 | [+0.1852, +0.2373] | <3e-04 |
| image | bio_lin | vim+gres (OTR) - vim | far | +0.0938 | [+0.0712, +0.1162] | <3e-04 |
| sequence | sn_zs | msp+gres (OTR) - msp | all | +0.0372 | [+0.0254, +0.0527] | <3e-04 |
| sequence | sn_zs | msp+gres (OTR) - msp | near | +0.0450 | [+0.0195, +0.0796] | <3e-04 |
| sequence | sn_zs | msp+gres (OTR) - msp | mid | +0.0501 | [+0.0403, +0.0603] | <3e-04 |
| sequence | sn_zs | msp+gres (OTR) - msp | far | +0.0110 | [+0.0017, +0.0195] | 0.338 |
| sequence | sn_zs | energy+gres (OTR) - energy | all | -0.0018 | [-0.0071, +0.0033] | 1.000 |
| sequence | sn_zs | energy+gres (OTR) - energy | near | -0.0126 | [-0.0215, -0.0042] | 0.170 |
| sequence | sn_zs | energy+gres (OTR) - energy | mid | +0.0235 | [+0.0168, +0.0309] | <3e-04 |
| sequence | sn_zs | energy+gres (OTR) - energy | far | -0.0156 | [-0.0244, -0.0090] | <3e-04 |
| sequence | sn_zs | knn+gres (OTR) - knn | all | +0.0555 | [+0.0426, +0.0693] | <3e-04 |
| sequence | sn_zs | knn+gres (OTR) - knn | near | +0.0211 | [+0.0016, +0.0420] | 0.603 |
| sequence | sn_zs | knn+gres (OTR) - knn | mid | +0.1352 | [+0.1119, +0.1603] | <3e-04 |
| sequence | sn_zs | knn+gres (OTR) - knn | far | +0.0130 | [+0.0018, +0.0247] | 0.473 |
| sequence | sn_zs | maha+++gres (OTR) - maha++ | all | +0.0785 | [+0.0624, +0.0960] | <3e-04 |
| sequence | sn_zs | maha+++gres (OTR) - maha++ | near | +0.0446 | [+0.0207, +0.0676] | <3e-04 |
| sequence | sn_zs | maha+++gres (OTR) - maha++ | mid | +0.1660 | [+0.1359, +0.1986] | <3e-04 |
| sequence | sn_zs | maha+++gres (OTR) - maha++ | far | +0.0260 | [+0.0106, +0.0440] | <3e-04 |
| sequence | sn_zs | vim+gres (OTR) - vim | all | +0.0119 | [+0.0030, +0.0209] | 0.322 |
| sequence | sn_zs | vim+gres (OTR) - vim | near | -0.0145 | [-0.0260, -0.0046] | 0.088 |
| sequence | sn_zs | vim+gres (OTR) - vim | mid | +0.0545 | [+0.0385, +0.0716] | <3e-04 |
| sequence | sn_zs | vim+gres (OTR) - vim | far | +0.0006 | [-0.0068, +0.0084] | 1.000 |
| sequence | sn_mca | msp+gres (OTR) - msp | all | +0.0483 | [+0.0351, +0.0660] | <3e-04 |
| sequence | sn_mca | msp+gres (OTR) - msp | near | +0.0582 | [+0.0296, +0.0980] | <3e-04 |
| sequence | sn_mca | msp+gres (OTR) - msp | mid | +0.0592 | [+0.0493, +0.0699] | <3e-04 |
| sequence | sn_mca | msp+gres (OTR) - msp | far | +0.0216 | [+0.0119, +0.0307] | <3e-04 |
| sequence | sn_mca | energy+gres (OTR) - energy | all | +0.0049 | [-0.0004, +0.0106] | 0.994 |
| sequence | sn_mca | energy+gres (OTR) - energy | near | -0.0024 | [-0.0121, +0.0086] | 1.000 |
| sequence | sn_mca | energy+gres (OTR) - energy | mid | +0.0278 | [+0.0212, +0.0351] | <3e-04 |
| sequence | sn_mca | energy+gres (OTR) - energy | far | -0.0111 | [-0.0184, -0.0054] | <3e-04 |
| sequence | sn_mca | knn+gres (OTR) - knn | all | +0.0534 | [+0.0414, +0.0667] | <3e-04 |
| sequence | sn_mca | knn+gres (OTR) - knn | near | +0.0275 | [+0.0074, +0.0489] | 0.153 |
| sequence | sn_mca | knn+gres (OTR) - knn | mid | +0.1207 | [+0.1002, +0.1428] | <3e-04 |
| sequence | sn_mca | knn+gres (OTR) - knn | far | +0.0132 | [+0.0034, +0.0230] | 0.153 |
| sequence | sn_mca | maha+++gres (OTR) - maha++ | all | +0.0755 | [+0.0603, +0.0917] | <3e-04 |
| sequence | sn_mca | maha+++gres (OTR) - maha++ | near | +0.0503 | [+0.0262, +0.0739] | <3e-04 |
| sequence | sn_mca | maha+++gres (OTR) - maha++ | mid | +0.1505 | [+0.1233, +0.1797] | <3e-04 |
| sequence | sn_mca | maha+++gres (OTR) - maha++ | far | +0.0249 | [+0.0111, +0.0418] | <3e-04 |
| sequence | sn_mca | vim+gres (OTR) - vim | all | +0.0134 | [+0.0053, +0.0217] | <3e-04 |
| sequence | sn_mca | vim+gres (OTR) - vim | near | -0.0092 | [-0.0200, +0.0003] | 0.885 |
| sequence | sn_mca | vim+gres (OTR) - vim | mid | +0.0520 | [+0.0376, +0.0671] | <3e-04 |
| sequence | sn_mca | vim+gres (OTR) - vim | far | +0.0016 | [-0.0051, +0.0089] | 1.000 |
| sequence | sn_lin | msp+gres (OTR) - msp | all | +0.0698 | [+0.0527, +0.0916] | <3e-04 |
| sequence | sn_lin | msp+gres (OTR) - msp | near | +0.0879 | [+0.0517, +0.1331] | <3e-04 |
| sequence | sn_lin | msp+gres (OTR) - msp | mid | +0.0823 | [+0.0686, +0.0968] | <3e-04 |
| sequence | sn_lin | msp+gres (OTR) - msp | far | +0.0294 | [+0.0172, +0.0407] | <3e-04 |
| sequence | sn_lin | energy+gres (OTR) - energy | all | +0.0483 | [+0.0332, +0.0678] | <3e-04 |
| sequence | sn_lin | energy+gres (OTR) - energy | near | +0.0623 | [+0.0312, +0.1033] | <3e-04 |
| sequence | sn_lin | energy+gres (OTR) - energy | mid | +0.0613 | [+0.0486, +0.0756] | <3e-04 |
| sequence | sn_lin | energy+gres (OTR) - energy | far | +0.0129 | [+0.0022, +0.0233] | 0.324 |
| sequence | sn_lin | knn+gres (OTR) - knn | all | +0.0555 | [+0.0426, +0.0693] | <3e-04 |
| sequence | sn_lin | knn+gres (OTR) - knn | near | +0.0211 | [+0.0016, +0.0420] | 0.603 |
| sequence | sn_lin | knn+gres (OTR) - knn | mid | +0.1352 | [+0.1119, +0.1603] | <3e-04 |
| sequence | sn_lin | knn+gres (OTR) - knn | far | +0.0130 | [+0.0018, +0.0247] | 0.473 |
| sequence | sn_lin | maha+++gres (OTR) - maha++ | all | +0.0785 | [+0.0624, +0.0960] | <3e-04 |
| sequence | sn_lin | maha+++gres (OTR) - maha++ | near | +0.0446 | [+0.0207, +0.0676] | <3e-04 |
| sequence | sn_lin | maha+++gres (OTR) - maha++ | mid | +0.1660 | [+0.1359, +0.1986] | <3e-04 |
| sequence | sn_lin | maha+++gres (OTR) - maha++ | far | +0.0260 | [+0.0106, +0.0440] | <3e-04 |
| sequence | sn_lin | vim+gres (OTR) - vim | all | +0.0151 | [+0.0058, +0.0247] | 0.019 |
| sequence | sn_lin | vim+gres (OTR) - vim | near | -0.0041 | [-0.0194, +0.0105] | 1.000 |
| sequence | sn_lin | vim+gres (OTR) - vim | mid | +0.0528 | [+0.0381, +0.0679] | <3e-04 |
| sequence | sn_lin | vim+gres (OTR) - vim | far | -0.0007 | [-0.0086, +0.0073] | 1.000 |
| sequence | dino_lin | msp+gres (OTR) - msp | all | +0.2560 | [+0.2220, +0.2901] | <3e-04 |
| sequence | dino_lin | msp+gres (OTR) - msp | near | +0.2047 | [+0.1515, +0.2515] | <3e-04 |
| sequence | dino_lin | msp+gres (OTR) - msp | mid | +0.2689 | [+0.2390, +0.2996] | <3e-04 |
| sequence | dino_lin | msp+gres (OTR) - msp | far | +0.3148 | [+0.2523, +0.3704] | <3e-04 |
| sequence | dino_lin | energy+gres (OTR) - energy | all | +0.2381 | [+0.2076, +0.2686] | <3e-04 |
| sequence | dino_lin | energy+gres (OTR) - energy | near | +0.2013 | [+0.1514, +0.2470] | <3e-04 |
| sequence | dino_lin | energy+gres (OTR) - energy | mid | +0.2381 | [+0.2088, +0.2662] | <3e-04 |
| sequence | dino_lin | energy+gres (OTR) - energy | far | +0.2913 | [+0.2386, +0.3363] | <3e-04 |
| sequence | dino_lin | knn+gres (OTR) - knn | all | +0.1550 | [+0.1247, +0.1901] | <3e-04 |
| sequence | dino_lin | knn+gres (OTR) - knn | near | +0.0988 | [+0.0437, +0.1721] | <3e-04 |
| sequence | dino_lin | knn+gres (OTR) - knn | mid | +0.3119 | [+0.2775, +0.3478] | <3e-04 |
| sequence | dino_lin | knn+gres (OTR) - knn | far | +0.0547 | [+0.0370, +0.0761] | <3e-04 |
| sequence | dino_lin | maha+++gres (OTR) - maha++ | all | +0.1608 | [+0.1353, +0.1898] | <3e-04 |
| sequence | dino_lin | maha+++gres (OTR) - maha++ | near | +0.1024 | [+0.0604, +0.1545] | <3e-04 |
| sequence | dino_lin | maha+++gres (OTR) - maha++ | mid | +0.3074 | [+0.2698, +0.3460] | <3e-04 |
| sequence | dino_lin | maha+++gres (OTR) - maha++ | far | +0.0756 | [+0.0562, +0.1008] | <3e-04 |
| sequence | dino_lin | vim+gres (OTR) - vim | all | +0.2133 | [+0.1854, +0.2407] | <3e-04 |
| sequence | dino_lin | vim+gres (OTR) - vim | near | +0.1872 | [+0.1376, +0.2341] | <3e-04 |
| sequence | dino_lin | vim+gres (OTR) - vim | mid | +0.2294 | [+0.2012, +0.2575] | <3e-04 |
| sequence | dino_lin | vim+gres (OTR) - vim | far | +0.2324 | [+0.1880, +0.2713] | <3e-04 |
| sequence | bio_lin | msp+gres (OTR) - msp | all | +0.2163 | [+0.1900, +0.2438] | <3e-04 |
| sequence | bio_lin | msp+gres (OTR) - msp | near | +0.2101 | [+0.1562, +0.2622] | <3e-04 |
| sequence | bio_lin | msp+gres (OTR) - msp | mid | +0.2263 | [+0.2002, +0.2520] | <3e-04 |
| sequence | bio_lin | msp+gres (OTR) - msp | far | +0.2138 | [+0.1759, +0.2512] | <3e-04 |
| sequence | bio_lin | energy+gres (OTR) - energy | all | +0.1920 | [+0.1649, +0.2214] | <3e-04 |
| sequence | bio_lin | energy+gres (OTR) - energy | near | +0.1942 | [+0.1446, +0.2475] | <3e-04 |
| sequence | bio_lin | energy+gres (OTR) - energy | mid | +0.2124 | [+0.1833, +0.2429] | <3e-04 |
| sequence | bio_lin | energy+gres (OTR) - energy | far | +0.1655 | [+0.1351, +0.1958] | <3e-04 |
| sequence | bio_lin | knn+gres (OTR) - knn | all | +0.1387 | [+0.1157, +0.1654] | <3e-04 |
| sequence | bio_lin | knn+gres (OTR) - knn | near | +0.0452 | [+0.0241, +0.0677] | <3e-04 |
| sequence | bio_lin | knn+gres (OTR) - knn | mid | +0.3192 | [+0.2774, +0.3653] | <3e-04 |
| sequence | bio_lin | knn+gres (OTR) - knn | far | +0.0648 | [+0.0411, +0.0897] | <3e-04 |
| sequence | bio_lin | maha+++gres (OTR) - maha++ | all | +0.1179 | [+0.0965, +0.1407] | <3e-04 |
| sequence | bio_lin | maha+++gres (OTR) - maha++ | near | +0.0903 | [+0.0576, +0.1283] | <3e-04 |
| sequence | bio_lin | maha+++gres (OTR) - maha++ | mid | +0.2312 | [+0.2013, +0.2618] | <3e-04 |
| sequence | bio_lin | maha+++gres (OTR) - maha++ | far | +0.0267 | [+0.0149, +0.0380] | <3e-04 |
| sequence | bio_lin | vim+gres (OTR) - vim | all | +0.1609 | [+0.1347, +0.1898] | <3e-04 |
| sequence | bio_lin | vim+gres (OTR) - vim | near | +0.1747 | [+0.1258, +0.2297] | <3e-04 |
| sequence | bio_lin | vim+gres (OTR) - vim | mid | +0.2098 | [+0.1812, +0.2391] | <3e-04 |
| sequence | bio_lin | vim+gres (OTR) - vim | far | +0.0846 | [+0.0621, +0.1071] | <3e-04 |

## Per unknown label (image level)

| Level | Label | n | Rows removed | MSP | Energy | gres full | gres OTR | MCA gres OTR | energy+gres OTR |
|---|---|---|---|---|---|---|---|---|---|
| near | pallass_squirrel | 131 | 5 | 0.750 | 0.916 | 0.966 | 0.940 | 0.953 | 0.936 |
| near | assam_or_rhesus_macaque | 105 | 8 | 0.856 | 0.829 | 0.936 | 0.654 | 0.625 | 0.796 |
| near | unidentified_partridge | 93 | 86 | 0.895 | 0.976 | 0.995 | 0.967 | 0.978 | 0.971 |
| near | red_junglefowl | 54 | 4 | 0.929 | 0.934 | 0.990 | 0.892 | 0.905 | 0.913 |
| near | grey_peacock_pheasant | 48 | 4 | 0.846 | 0.925 | 0.985 | 0.910 | 0.905 | 0.915 |
| near | malayan_porcupine | 47 | 7 | 0.818 | 0.915 | 0.985 | 0.884 | 0.880 | 0.898 |
| near | red_muntjac | 20 | 7 | 0.762 | 0.736 | 0.867 | 0.549 | 0.554 | 0.714 |
| near | red_shanked_douc | 17 | 1 | 0.879 | 0.917 | 0.943 | 0.910 | 0.923 | 0.910 |
| near | large_indian_civet | 13 | 3 | 0.912 | 0.972 | 0.998 | 0.971 | 0.975 | 0.973 |
| near | black_giant_squirrel | 12 | 3 | 0.816 | 0.901 | 0.931 | 0.914 | 0.939 | 0.913 |
| near | hog_badger | 6 | 2 | 0.619 | 0.634 | 0.910 | 0.468 | 0.460 | 0.612 |
| mid | unidentified_murid | 300 | 37 | 0.895 | 0.910 | 0.988 | 0.955 | 0.953 | 0.948 |
| mid | spotted_linsang | 55 | 2 | 0.924 | 0.973 | 0.989 | 0.968 | 0.971 | 0.971 |
| mid | northern_treeshrew | 38 | 7 | 0.751 | 0.862 | 0.939 | 0.915 | 0.925 | 0.900 |
| mid | chevrotain | 19 | 8 | 0.914 | 0.958 | 0.980 | 0.942 | 0.960 | 0.950 |
| mid | leopard_cat | 7 | 3 | 0.750 | 0.970 | 0.996 | 0.981 | 0.986 | 0.981 |
| mid | pangolin | 7 | 4 | 0.934 | 0.974 | 0.971 | 0.954 | 0.964 | 0.960 |
| mid | bamboo_rat | 6 | 4 | 0.912 | 0.965 | 0.899 | 0.899 | 0.915 | 0.930 |
| mid | asiatic_black_bear | 3 | 5 | 0.914 | 0.975 | 0.984 | 0.966 | 0.981 | 0.969 |
| mid | sun_bear | 3 | 1 | 0.794 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 |
| far | unidentified_bird | 300 | 1356 | 0.946 | 0.987 | 0.988 | 0.946 | 0.956 | 0.963 |
| far | blue_whistling_thrush | 55 | 3 | 0.965 | 0.990 | 0.995 | 0.990 | 0.993 | 0.991 |
| far | scaly_thrush | 17 | 3 | 0.921 | 0.986 | 0.996 | 0.991 | 0.995 | 0.992 |
| far | siberian_thrush | 6 | 4 | 0.918 | 0.949 | 0.972 | 0.971 | 0.976 | 0.968 |
| far | orange_headed_thrush | 1 | 4 | 0.990 | 1.000 | 0.998 | 0.997 | 0.998 | 0.998 |
