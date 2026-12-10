# SWG-16 open-set: post-hoc analyses of the once-scored test

Source: reports/osr16/osr16_test.json. Scores rebuilt with the locked val choices; every point AUROC and the stored CIs were re-checked before these numbers were computed. Image level unless stated. Bootstrap: the same 4000 paired location draws (seed 43).

## A. Does SpeciesNet already know the unknown animals?

Over its own 2,498 classes, SpeciesNet's image-level top-1 names the unknown animal for **83.5%** of the 1363 unknown images (same genus or group: 86.1%), and calls it one of the 16 known taxa for 7.1%. For comparison, it names the correct known species on 88.1% of known test images.

### AUROC by subset of unknown images (vs all 1,440 known test images)

| Subset | n (near/mid/far) | Energy (zero-shot) | gres | MCA gres | DINOv3 kNN | BioCLIP maha++ |
|---|---|---|---|---|---|---|
| SpeciesNet names it | 1138 (450/361/327) | 0.939 [0.925, 0.951] | 0.989 [0.984, 0.992] | 0.992 [0.988, 0.995] | 0.730 [0.682, 0.773] | 0.766 [0.731, 0.799] |
| SpeciesNet does not name it | 225 (96/77/52) | 0.896 [0.871, 0.920] | 0.921 [0.902, 0.940] | 0.927 [0.907, 0.945] | 0.698 [0.647, 0.746] | 0.754 [0.715, 0.793] |
| named, species-level label | 509 (363/75/71) | 0.921 [0.899, 0.941] | 0.984 [0.978, 0.989] | 0.988 [0.982, 0.992] | 0.734 [0.647, 0.816] | 0.730 [0.670, 0.790] |
| SpeciesNet top-1 is a known taxon | 97 (65/21/11) | 0.808 [0.772, 0.842] | 0.851 [0.825, 0.876] | 0.859 [0.833, 0.884] | 0.653 [0.573, 0.728] | 0.680 [0.629, 0.732] |
| identified species | 670 (453/138/79) | 0.911 [0.887, 0.932] | 0.966 [0.954, 0.975] | 0.971 [0.960, 0.980] | 0.721 [0.651, 0.788] | 0.722 [0.669, 0.776] |
| unidentified_* groups | 693 (93/300/300) | 0.952 [0.941, 0.963] | 0.989 [0.984, 0.993] | 0.991 [0.987, 0.994] | 0.728 [0.688, 0.762] | 0.804 [0.775, 0.830] |

Paired difference gres - zero-shot energy on each subset (same draws):

| Subset | gres - energy | 95% CI | p | MCA gres - energy | 95% CI | p |
|---|---|---|---|---|---|---|
| SpeciesNet names it | +0.0499 | [+0.0399, +0.0610] | <3e-04 | +0.0529 | [+0.0425, +0.0643] | <3e-04 |
| SpeciesNet does not name it | +0.0251 | [+0.0133, +0.0374] | <3e-04 | +0.0304 | [+0.0186, +0.0430] | <3e-04 |
| named, species-level label | +0.0627 | [+0.0464, +0.0807] | <3e-04 | +0.0666 | [+0.0497, +0.0849] | <3e-04 |
| SpeciesNet top-1 is a known taxon | +0.0430 | [+0.0225, +0.0640] | <3e-04 | +0.0515 | [+0.0315, +0.0732] | <3e-04 |
| identified species | +0.0554 | [+0.0416, +0.0706] | <3e-04 | +0.0604 | [+0.0465, +0.0759] | <3e-04 |
| unidentified_* groups | +0.0365 | [+0.0279, +0.0462] | <3e-04 | +0.0383 | [+0.0295, +0.0483] | <3e-04 |

### Per unknown species

Named = SpeciesNet top-1 is the species (or its group for unidentified/genus labels). Accepted = share of the species' images scored as known at the 95%-TPR threshold (lower is better).

| Level | Species | n | Named | Top-1 known | Absorbed by (16-way) | Median mass16 | Accepted gres | Accepted energy | AUROC energy | AUROC gres | AUROC MCA gres |
|---|---|---|---|---|---|---|---|---|---|---|---|
| near | pallass_squirrel | 131 | 0.76 | 0.12 | red_cheeked_squirrel (118) | 0.043 | 0.24 | 0.68 | 0.916 | 0.966 | 0.974 |
| near | assam_or_rhesus_macaque | 105 | 0.73 | 0.26 | pig_tailed_macaque (62) | 0.152 | 0.48 | 0.95 | 0.829 | 0.936 | 0.938 |
| near | unidentified_partridge | 93 | 0.94 | 0.00 | red_cheeked_squirrel (41) | 0.001 | 0.02 | 0.15 | 0.976 | 0.995 | 0.997 |
| near | red_junglefowl | 54 | 0.96 | 0.02 | silver_pheasant (25) | 0.002 | 0.04 | 0.67 | 0.934 | 0.990 | 0.992 |
| near | grey_peacock_pheasant | 48 | 0.94 | 0.04 | silver_pheasant (43) | 0.003 | 0.08 | 0.56 | 0.925 | 0.985 | 0.987 |
| near | malayan_porcupine | 47 | 0.98 | 0.02 | asiatic_brush_tailed_porcupine (44) | 0.007 | 0.06 | 0.55 | 0.915 | 0.985 | 0.991 |
| near | red_muntjac | 20 | 0.60 | 0.40 | roosevelts_muntjac_group (16) | 0.319 | 0.75 | 1.00 | 0.736 | 0.867 | 0.872 |
| near | red_shanked_douc | 17 | 0.65 | 0.29 | yellow_throated_marten (4) | 0.019 | 0.41 | 0.41 | 0.917 | 0.943 | 0.951 |
| near | large_indian_civet | 13 | 0.92 | 0.00 | masked_palm_civet (6) | 0.000 | 0.00 | 0.23 | 0.972 | 0.998 | 0.999 |
| near | black_giant_squirrel | 12 | 0.33 | 0.25 | yellow_throated_marten (10) | 0.169 | 0.58 | 0.92 | 0.901 | 0.931 | 0.952 |
| near | hog_badger | 6 | 0.67 | 0.33 | crab_eating_mongoose (5) | 0.258 | 0.67 | 1.00 | 0.634 | 0.910 | 0.916 |
| mid | unidentified_murid | 300 | 0.88 | 0.02 | ferret_badger (253) | 0.005 | 0.05 | 0.74 | 0.910 | 0.988 | 0.990 |
| mid | spotted_linsang | 55 | 0.82 | 0.04 | annamite_striped_rabbit (29) | 0.000 | 0.07 | 0.18 | 0.973 | 0.989 | 0.991 |
| mid | northern_treeshrew | 38 | 0.53 | 0.26 | red_cheeked_squirrel (34) | 0.138 | 0.47 | 0.87 | 0.862 | 0.939 | 0.953 |
| mid | chevrotain | 19 | 0.79 | 0.00 | large_antlered_muntjac (9) | 0.009 | 0.16 | 0.37 | 0.958 | 0.980 | 0.988 |
| mid | leopard_cat | 7 | 0.86 | 0.00 | common_palm_civet (6) | 0.001 | 0.00 | 0.29 | 0.970 | 0.996 | 0.995 |
| mid | pangolin | 7 | 0.86 | 0.14 | crab_eating_mongoose (3) | 0.001 | 0.29 | 0.29 | 0.974 | 0.971 | 0.983 |
| mid | bamboo_rat | 6 | 0.00 | 0.50 | asiatic_brush_tailed_porcupine (3) | 0.344 | 0.67 | 0.33 | 0.965 | 0.899 | 0.915 |
| mid | asiatic_black_bear | 3 | 0.33 | 0.00 | chinese_serow (2) | 0.000 | 0.00 | 0.33 | 0.975 | 0.984 | 0.993 |
| mid | sun_bear | 3 | 1.00 | 0.00 | masked_palm_civet (3) | 0.000 | 0.00 | 0.00 | 0.999 | 0.999 | 1.000 |
| far | unidentified_bird | 300 | 0.85 | 0.03 | red_cheeked_squirrel (116) | 0.001 | 0.05 | 0.04 | 0.987 | 0.988 | 0.990 |
| far | blue_whistling_thrush | 55 | 0.98 | 0.02 | red_cheeked_squirrel (26) | 0.000 | 0.04 | 0.04 | 0.990 | 0.995 | 0.996 |
| far | scaly_thrush | 17 | 0.94 | 0.00 | red_cheeked_squirrel (11) | 0.001 | 0.00 | 0.00 | 0.986 | 0.996 | 0.998 |
| far | siberian_thrush | 6 | 0.17 | 0.17 | red_cheeked_squirrel (4) | 0.018 | 0.17 | 0.50 | 0.949 | 0.972 | 0.976 |
| far | orange_headed_thrush | 1 | 0.00 | 0.00 | annamite_striped_rabbit (1) | 0.001 | 0.00 | 0.00 | 1.000 | 0.998 | 0.999 |

## B. Paired bootstrap of AUROC differences

Delta = difference of point AUROCs; 95% paired bootstrap CI; two-sided bootstrap p (resolution 1/4000); Holm within each family.

### H1_combo_vs_base (100 tests)

| Comparison | Level | Delta | 95% CI | p | p Holm |
|---|---|---|---|---|---|
| sn_zs: msp+gres - msp | all | +0.0829 | [+0.0692, +0.0995] | <3e-04 | <3e-04 |
| sn_zs: msp+gres - msp | near | +0.1114 | [+0.0864, +0.1420] | <3e-04 | <3e-04 |
| sn_zs: msp+gres - msp | mid | +0.0844 | [+0.0719, +0.0975] | <3e-04 | <3e-04 |
| sn_zs: msp+gres - msp | far | +0.0402 | [+0.0308, +0.0495] | <3e-04 | <3e-04 |
| sn_zs: energy+gres - energy | all | +0.0416 | [+0.0338, +0.0502] | <3e-04 | <3e-04 |
| sn_zs: energy+gres - energy | near | +0.0542 | [+0.0436, +0.0648] | <3e-04 | <3e-04 |
| sn_zs: energy+gres - energy | mid | +0.0590 | [+0.0470, +0.0723] | <3e-04 | <3e-04 |
| sn_zs: energy+gres - energy | far | +0.0035 | [+0.0002, +0.0067] | 0.035 | 0.035 |
| sn_zs: knn+gres - knn | all | +0.1055 | [+0.0891, +0.1239] | <3e-04 | <3e-04 |
| sn_zs: knn+gres - knn | near | +0.0934 | [+0.0741, +0.1148] | <3e-04 | <3e-04 |
| sn_zs: knn+gres - knn | mid | +0.1813 | [+0.1535, +0.2114] | <3e-04 | <3e-04 |
| sn_zs: knn+gres - knn | far | +0.0352 | [+0.0233, +0.0502] | <3e-04 | <3e-04 |
| sn_zs: maha+++gres - maha++ | all | +0.1310 | [+0.1120, +0.1512] | <3e-04 | <3e-04 |
| sn_zs: maha+++gres - maha++ | near | +0.1217 | [+0.0993, +0.1446] | <3e-04 | <3e-04 |
| sn_zs: maha+++gres - maha++ | mid | +0.2161 | [+0.1834, +0.2517] | <3e-04 | <3e-04 |
| sn_zs: maha+++gres - maha++ | far | +0.0459 | [+0.0298, +0.0666] | <3e-04 | <3e-04 |
| sn_zs: vim+gres - vim | all | +0.0487 | [+0.0372, +0.0610] | <3e-04 | <3e-04 |
| sn_zs: vim+gres - vim | near | +0.0403 | [+0.0288, +0.0531] | <3e-04 | <3e-04 |
| sn_zs: vim+gres - vim | mid | +0.0886 | [+0.0695, +0.1098] | <3e-04 | <3e-04 |
| sn_zs: vim+gres - vim | far | +0.0146 | [+0.0077, +0.0238] | <3e-04 | <3e-04 |
| sn_mca: msp+gres - msp | all | +0.1008 | [+0.0849, +0.1197] | <3e-04 | <3e-04 |
| sn_mca: msp+gres - msp | near | +0.1364 | [+0.1082, +0.1694] | <3e-04 | <3e-04 |
| sn_mca: msp+gres - msp | mid | +0.1016 | [+0.0876, +0.1163] | <3e-04 | <3e-04 |
| sn_mca: msp+gres - msp | far | +0.0488 | [+0.0385, +0.0599] | <3e-04 | <3e-04 |
| sn_mca: energy+gres - energy | all | +0.0483 | [+0.0394, +0.0579] | <3e-04 | <3e-04 |
| sn_mca: energy+gres - energy | near | +0.0640 | [+0.0510, +0.0771] | <3e-04 | <3e-04 |
| sn_mca: energy+gres - energy | mid | +0.0671 | [+0.0546, +0.0810] | <3e-04 | <3e-04 |
| sn_mca: energy+gres - energy | far | +0.0041 | [+0.0013, +0.0070] | 0.002 | 0.004 |
| sn_mca: knn+gres - knn | all | +0.1053 | [+0.0890, +0.1239] | <3e-04 | <3e-04 |
| sn_mca: knn+gres - knn | near | +0.0990 | [+0.0784, +0.1213] | <3e-04 | <3e-04 |
| sn_mca: knn+gres - knn | mid | +0.1767 | [+0.1496, +0.2071] | <3e-04 | <3e-04 |
| sn_mca: knn+gres - knn | far | +0.0317 | [+0.0211, +0.0446] | <3e-04 | <3e-04 |
| sn_mca: maha+++gres - maha++ | all | +0.1299 | [+0.1109, +0.1503] | <3e-04 | <3e-04 |
| sn_mca: maha+++gres - maha++ | near | +0.1232 | [+0.1007, +0.1463] | <3e-04 | <3e-04 |
| sn_mca: maha+++gres - maha++ | mid | +0.2139 | [+0.1812, +0.2491] | <3e-04 | <3e-04 |
| sn_mca: maha+++gres - maha++ | far | +0.0426 | [+0.0277, +0.0615] | <3e-04 | <3e-04 |
| sn_mca: vim+gres - vim | all | +0.0520 | [+0.0410, +0.0639] | <3e-04 | <3e-04 |
| sn_mca: vim+gres - vim | near | +0.0451 | [+0.0338, +0.0580] | <3e-04 | <3e-04 |
| sn_mca: vim+gres - vim | mid | +0.0938 | [+0.0744, +0.1148] | <3e-04 | <3e-04 |
| sn_mca: vim+gres - vim | far | +0.0137 | [+0.0073, +0.0222] | <3e-04 | <3e-04 |
| sn_lin: msp+gres - msp | all | +0.1259 | [+0.1062, +0.1488] | <3e-04 | <3e-04 |
| sn_lin: msp+gres - msp | near | +0.1757 | [+0.1424, +0.2143] | <3e-04 | <3e-04 |
| sn_lin: msp+gres - msp | mid | +0.1187 | [+0.1030, +0.1356] | <3e-04 | <3e-04 |
| sn_lin: msp+gres - msp | far | +0.0623 | [+0.0495, +0.0768] | <3e-04 | <3e-04 |
| sn_lin: energy+gres - energy | all | +0.1097 | [+0.0905, +0.1313] | <3e-04 | <3e-04 |
| sn_lin: energy+gres - energy | near | +0.1606 | [+0.1286, +0.1978] | <3e-04 | <3e-04 |
| sn_lin: energy+gres - energy | mid | +0.1016 | [+0.0858, +0.1187] | <3e-04 | <3e-04 |
| sn_lin: energy+gres - energy | far | +0.0457 | [+0.0354, +0.0579] | <3e-04 | <3e-04 |
| sn_lin: knn+gres - knn | all | +0.1055 | [+0.0891, +0.1239] | <3e-04 | <3e-04 |
| sn_lin: knn+gres - knn | near | +0.0934 | [+0.0741, +0.1148] | <3e-04 | <3e-04 |
| sn_lin: knn+gres - knn | mid | +0.1813 | [+0.1535, +0.2114] | <3e-04 | <3e-04 |
| sn_lin: knn+gres - knn | far | +0.0352 | [+0.0233, +0.0502] | <3e-04 | <3e-04 |
| sn_lin: maha+++gres - maha++ | all | +0.1310 | [+0.1120, +0.1512] | <3e-04 | <3e-04 |
| sn_lin: maha+++gres - maha++ | near | +0.1217 | [+0.0993, +0.1446] | <3e-04 | <3e-04 |
| sn_lin: maha+++gres - maha++ | mid | +0.2161 | [+0.1834, +0.2517] | <3e-04 | <3e-04 |
| sn_lin: maha+++gres - maha++ | far | +0.0459 | [+0.0298, +0.0666] | <3e-04 | <3e-04 |
| sn_lin: vim+gres - vim | all | +0.0587 | [+0.0475, +0.0708] | <3e-04 | <3e-04 |
| sn_lin: vim+gres - vim | near | +0.0668 | [+0.0508, +0.0838] | <3e-04 | <3e-04 |
| sn_lin: vim+gres - vim | mid | +0.0859 | [+0.0684, +0.1043] | <3e-04 | <3e-04 |
| sn_lin: vim+gres - vim | far | +0.0155 | [+0.0084, +0.0250] | <3e-04 | <3e-04 |
| dino_lin: msp+gres - msp | all | +0.3680 | [+0.3376, +0.3977] | <3e-04 | <3e-04 |
| dino_lin: msp+gres - msp | near | +0.3810 | [+0.3394, +0.4144] | <3e-04 | <3e-04 |
| dino_lin: msp+gres - msp | mid | +0.3313 | [+0.3019, +0.3607] | <3e-04 | <3e-04 |
| dino_lin: msp+gres - msp | far | +0.3918 | [+0.3356, +0.4383] | <3e-04 | <3e-04 |
| dino_lin: energy+gres - energy | all | +0.3422 | [+0.3146, +0.3688] | <3e-04 | <3e-04 |
| dino_lin: energy+gres - energy | near | +0.3791 | [+0.3393, +0.4126] | <3e-04 | <3e-04 |
| dino_lin: energy+gres - energy | mid | +0.2893 | [+0.2594, +0.3186] | <3e-04 | <3e-04 |
| dino_lin: energy+gres - energy | far | +0.3503 | [+0.3047, +0.3906] | <3e-04 | <3e-04 |
| dino_lin: knn+gres - knn | all | +0.2347 | [+0.2005, +0.2731] | <3e-04 | <3e-04 |
| dino_lin: knn+gres - knn | near | +0.2228 | [+0.1611, +0.2919] | <3e-04 | <3e-04 |
| dino_lin: knn+gres - knn | mid | +0.3792 | [+0.3406, +0.4205] | <3e-04 | <3e-04 |
| dino_lin: knn+gres - knn | far | +0.0849 | [+0.0631, +0.1131] | <3e-04 | <3e-04 |
| dino_lin: maha+++gres - maha++ | all | +0.2426 | [+0.2131, +0.2744] | <3e-04 | <3e-04 |
| dino_lin: maha+++gres - maha++ | near | +0.2278 | [+0.1864, +0.2723] | <3e-04 | <3e-04 |
| dino_lin: maha+++gres - maha++ | mid | +0.3717 | [+0.3315, +0.4123] | <3e-04 | <3e-04 |
| dino_lin: maha+++gres - maha++ | far | +0.1149 | [+0.0901, +0.1485] | <3e-04 | <3e-04 |
| dino_lin: vim+gres - vim | all | +0.3144 | [+0.2881, +0.3397] | <3e-04 | <3e-04 |
| dino_lin: vim+gres - vim | near | +0.3594 | [+0.3188, +0.3944] | <3e-04 | <3e-04 |
| dino_lin: vim+gres - vim | mid | +0.2803 | [+0.2521, +0.3086] | <3e-04 | <3e-04 |
| dino_lin: vim+gres - vim | far | +0.2890 | [+0.2485, +0.3241] | <3e-04 | <3e-04 |
| bio_lin: msp+gres - msp | all | +0.3213 | [+0.2948, +0.3498] | <3e-04 | <3e-04 |
| bio_lin: msp+gres - msp | near | +0.3908 | [+0.3475, +0.4306] | <3e-04 | <3e-04 |
| bio_lin: msp+gres - msp | mid | +0.2783 | [+0.2512, +0.3056] | <3e-04 | <3e-04 |
| bio_lin: msp+gres - msp | far | +0.2710 | [+0.2395, +0.3029] | <3e-04 | <3e-04 |
| bio_lin: energy+gres - energy | all | +0.2870 | [+0.2599, +0.3160] | <3e-04 | <3e-04 |
| bio_lin: energy+gres - energy | near | +0.3607 | [+0.3216, +0.4009] | <3e-04 | <3e-04 |
| bio_lin: energy+gres - energy | mid | +0.2555 | [+0.2269, +0.2853] | <3e-04 | <3e-04 |
| bio_lin: energy+gres - energy | far | +0.2174 | [+0.1915, +0.2446] | <3e-04 | <3e-04 |
| bio_lin: knn+gres - knn | all | +0.2108 | [+0.1860, +0.2397] | <3e-04 | <3e-04 |
| bio_lin: knn+gres - knn | near | +0.1558 | [+0.1241, +0.1898] | <3e-04 | <3e-04 |
| bio_lin: knn+gres - knn | mid | +0.3837 | [+0.3399, +0.4310] | <3e-04 | <3e-04 |
| bio_lin: knn+gres - knn | far | +0.0903 | [+0.0651, +0.1167] | <3e-04 | <3e-04 |
| bio_lin: maha+++gres - maha++ | all | +0.1976 | [+0.1724, +0.2240] | <3e-04 | <3e-04 |
| bio_lin: maha+++gres - maha++ | near | +0.2243 | [+0.1897, +0.2584] | <3e-04 | <3e-04 |
| bio_lin: maha+++gres - maha++ | mid | +0.2863 | [+0.2519, +0.3225] | <3e-04 | <3e-04 |
| bio_lin: maha+++gres - maha++ | far | +0.0567 | [+0.0435, +0.0716] | <3e-04 | <3e-04 |
| bio_lin: vim+gres - vim | all | +0.2511 | [+0.2230, +0.2816] | <3e-04 | <3e-04 |
| bio_lin: vim+gres - vim | near | +0.3336 | [+0.2929, +0.3759] | <3e-04 | <3e-04 |
| bio_lin: vim+gres - vim | mid | +0.2539 | [+0.2256, +0.2832] | <3e-04 | <3e-04 |
| bio_lin: vim+gres - vim | far | +0.1292 | [+0.1085, +0.1508] | <3e-04 | <3e-04 |

### H1_gres_vs_combo (24 tests)

| Comparison | Level | Delta | 95% CI | p | p Holm |
|---|---|---|---|---|---|
| sn_zs: gres - energy+gres | all | +0.0042 | [+0.0025, +0.0062] | <3e-04 | <3e-04 |
| sn_zs: gres - energy+gres | near | +0.0084 | [+0.0050, +0.0126] | <3e-04 | <3e-04 |
| sn_zs: gres - energy+gres | mid | +0.0032 | [+0.0013, +0.0053] | <3e-04 | <3e-04 |
| sn_zs: gres - energy+gres | far | -0.0008 | [-0.0019, -0.0000] | 0.050 | 0.250 |
| sn_mca: gres - energy+gres | all | +0.0050 | [+0.0032, +0.0072] | <3e-04 | <3e-04 |
| sn_mca: gres - energy+gres | near | +0.0103 | [+0.0063, +0.0156] | <3e-04 | <3e-04 |
| sn_mca: gres - energy+gres | mid | +0.0030 | [+0.0014, +0.0049] | <3e-04 | <3e-04 |
| sn_mca: gres - energy+gres | far | -0.0004 | [-0.0013, +0.0003] | 0.255 | 0.670 |
| sn_lin: gres - energy+gres | all | +0.0078 | [+0.0053, +0.0107] | <3e-04 | <3e-04 |
| sn_lin: gres - energy+gres | near | +0.0140 | [+0.0091, +0.0204] | <3e-04 | <3e-04 |
| sn_lin: gres - energy+gres | mid | +0.0067 | [+0.0033, +0.0110] | <3e-04 | <3e-04 |
| sn_lin: gres - energy+gres | far | -0.0000 | [-0.0021, +0.0016] | 0.894 | 0.894 |
| dino_lin: gres - energy+gres | all | +0.0131 | [+0.0092, +0.0176] | <3e-04 | <3e-04 |
| dino_lin: gres - energy+gres | near | +0.0252 | [+0.0175, +0.0344] | <3e-04 | <3e-04 |
| dino_lin: gres - energy+gres | mid | +0.0074 | [+0.0031, +0.0132] | <3e-04 | <3e-04 |
| dino_lin: gres - energy+gres | far | +0.0022 | [+0.0003, +0.0040] | 0.016 | 0.096 |
| bio_lin: gres - energy+gres | all | +0.0155 | [+0.0107, +0.0215] | <3e-04 | <3e-04 |
| bio_lin: gres - energy+gres | near | +0.0333 | [+0.0232, +0.0466] | <3e-04 | <3e-04 |
| bio_lin: gres - energy+gres | mid | +0.0063 | [+0.0028, +0.0103] | <3e-04 | <3e-04 |
| bio_lin: gres - energy+gres | far | +0.0007 | [-0.0001, +0.0015] | 0.103 | 0.414 |
| sn_zs: gres - energy (best base) | all | +0.0458 | [+0.0367, +0.0557] | <3e-04 | <3e-04 |
| sn_zs: gres - energy (best base) | near | +0.0626 | [+0.0498, +0.0759] | <3e-04 | <3e-04 |
| sn_zs: gres - energy (best base) | mid | +0.0622 | [+0.0490, +0.0766] | <3e-04 | <3e-04 |
| sn_zs: gres - energy (best base) | far | +0.0027 | [-0.0015, +0.0066] | 0.224 | 0.670 |

### H2_sequence_vs_image (68 tests)

| Comparison | Level | Delta | 95% CI | p | p Holm |
|---|---|---|---|---|---|
| sn_zs: msp sequence - image | all | +0.0067 | [+0.0033, +0.0097] | <3e-04 | <3e-04 |
| sn_zs: msp sequence - image | near | +0.0067 | [-0.0003, +0.0138] | 0.058 | 0.460 |
| sn_zs: msp sequence - image | mid | +0.0048 | [+0.0011, +0.0084] | 0.007 | 0.082 |
| sn_zs: msp sequence - image | far | +0.0088 | [+0.0052, +0.0122] | <3e-04 | <3e-04 |
| sn_zs: energy sequence - image | all | +0.0101 | [+0.0073, +0.0131] | <3e-04 | <3e-04 |
| sn_zs: energy sequence - image | near | +0.0131 | [+0.0096, +0.0170] | <3e-04 | <3e-04 |
| sn_zs: energy sequence - image | mid | +0.0116 | [+0.0079, +0.0159] | <3e-04 | <3e-04 |
| sn_zs: energy sequence - image | far | +0.0038 | [+0.0015, +0.0062] | <3e-04 | <3e-04 |
| sn_zs: energy+gres sequence - image | all | +0.0057 | [+0.0040, +0.0077] | <3e-04 | <3e-04 |
| sn_zs: energy+gres sequence - image | near | +0.0094 | [+0.0061, +0.0136] | <3e-04 | <3e-04 |
| sn_zs: energy+gres sequence - image | mid | +0.0036 | [+0.0023, +0.0052] | <3e-04 | <3e-04 |
| sn_zs: energy+gres sequence - image | far | +0.0028 | [+0.0008, +0.0049] | <3e-04 | <3e-04 |
| sn_zs: gres sequence - image | all | +0.0043 | [+0.0029, +0.0059] | <3e-04 | <3e-04 |
| sn_zs: gres sequence - image | near | +0.0068 | [+0.0044, +0.0098] | <3e-04 | <3e-04 |
| sn_zs: gres sequence - image | mid | +0.0029 | [+0.0015, +0.0043] | <3e-04 | <3e-04 |
| sn_zs: gres sequence - image | far | +0.0025 | [+0.0004, +0.0045] | 0.006 | 0.078 |
| sn_mca: msp sequence - image | all | +0.0058 | [+0.0019, +0.0093] | 0.002 | 0.030 |
| sn_mca: msp sequence - image | near | +0.0078 | [-0.0003, +0.0162] | 0.061 | 0.460 |
| sn_mca: msp sequence - image | mid | +0.0018 | [-0.0021, +0.0057] | 0.376 | 1.000 |
| sn_mca: msp sequence - image | far | +0.0074 | [+0.0041, +0.0105] | <3e-04 | <3e-04 |
| sn_mca: energy sequence - image | all | +0.0090 | [+0.0065, +0.0117] | <3e-04 | <3e-04 |
| sn_mca: energy sequence - image | near | +0.0120 | [+0.0088, +0.0155] | <3e-04 | <3e-04 |
| sn_mca: energy sequence - image | mid | +0.0106 | [+0.0069, +0.0146] | <3e-04 | <3e-04 |
| sn_mca: energy sequence - image | far | +0.0028 | [+0.0012, +0.0044] | <3e-04 | <3e-04 |
| sn_mca: energy+gres sequence - image | all | +0.0053 | [+0.0035, +0.0075] | <3e-04 | <3e-04 |
| sn_mca: energy+gres sequence - image | near | +0.0094 | [+0.0056, +0.0142] | <3e-04 | <3e-04 |
| sn_mca: energy+gres sequence - image | mid | +0.0027 | [+0.0016, +0.0039] | <3e-04 | <3e-04 |
| sn_mca: energy+gres sequence - image | far | +0.0025 | [+0.0006, +0.0045] | <3e-04 | <3e-04 |
| sn_mca: gres sequence - image | all | +0.0039 | [+0.0025, +0.0055] | <3e-04 | <3e-04 |
| sn_mca: gres sequence - image | near | +0.0064 | [+0.0039, +0.0096] | <3e-04 | <3e-04 |
| sn_mca: gres sequence - image | mid | +0.0023 | [+0.0011, +0.0037] | <3e-04 | <3e-04 |
| sn_mca: gres sequence - image | far | +0.0021 | [+0.0003, +0.0040] | 0.012 | 0.120 |
| sn_lin: msp sequence - image | all | +0.0033 | [-0.0011, +0.0074] | 0.138 | 0.828 |
| sn_lin: msp sequence - image | near | +0.0046 | [-0.0042, +0.0139] | 0.293 | 1.000 |
| sn_lin: msp sequence - image | mid | -0.0003 | [-0.0057, +0.0047] | 0.903 | 1.000 |
| sn_lin: msp sequence - image | far | +0.0057 | [+0.0022, +0.0084] | 5.0e-04 | 0.008 |
| sn_lin: energy sequence - image | all | +0.0146 | [+0.0110, +0.0186] | <3e-04 | <3e-04 |
| sn_lin: energy sequence - image | near | +0.0166 | [+0.0126, +0.0211] | <3e-04 | <3e-04 |
| sn_lin: energy sequence - image | mid | +0.0155 | [+0.0105, +0.0210] | <3e-04 | <3e-04 |
| sn_lin: energy sequence - image | far | +0.0106 | [+0.0066, +0.0150] | <3e-04 | <3e-04 |
| sn_lin: energy+gres sequence - image | all | +0.0067 | [+0.0049, +0.0087] | <3e-04 | <3e-04 |
| sn_lin: energy+gres sequence - image | near | +0.0106 | [+0.0071, +0.0152] | <3e-04 | <3e-04 |
| sn_lin: energy+gres sequence - image | mid | +0.0044 | [+0.0028, +0.0063] | <3e-04 | <3e-04 |
| sn_lin: energy+gres sequence - image | far | +0.0035 | [+0.0009, +0.0062] | <3e-04 | <3e-04 |
| dino_lin: msp sequence - image | all | +0.0073 | [+0.0040, +0.0104] | <3e-04 | <3e-04 |
| dino_lin: msp sequence - image | near | +0.0094 | [+0.0040, +0.0158] | <3e-04 | <3e-04 |
| dino_lin: msp sequence - image | mid | +0.0053 | [+0.0014, +0.0093] | 0.006 | 0.078 |
| dino_lin: msp sequence - image | far | +0.0064 | [+0.0011, +0.0109] | 0.017 | 0.149 |
| dino_lin: energy sequence - image | all | +0.0067 | [+0.0028, +0.0108] | <3e-04 | <3e-04 |
| dino_lin: energy sequence - image | near | +0.0018 | [-0.0031, +0.0070] | 0.453 | 1.000 |
| dino_lin: energy sequence - image | mid | +0.0114 | [+0.0075, +0.0154] | <3e-04 | <3e-04 |
| dino_lin: energy sequence - image | far | +0.0082 | [+0.0041, +0.0128] | <3e-04 | <3e-04 |
| dino_lin: energy+gres sequence - image | all | +0.0088 | [+0.0063, +0.0118] | <3e-04 | <3e-04 |
| dino_lin: energy+gres sequence - image | near | +0.0147 | [+0.0097, +0.0213] | <3e-04 | <3e-04 |
| dino_lin: energy+gres sequence - image | mid | +0.0057 | [+0.0030, +0.0089] | <3e-04 | <3e-04 |
| dino_lin: energy+gres sequence - image | far | +0.0038 | [+0.0010, +0.0068] | <3e-04 | <3e-04 |
| bio_lin: msp sequence - image | all | +0.0089 | [+0.0061, +0.0121] | <3e-04 | <3e-04 |
| bio_lin: msp sequence - image | near | +0.0093 | [+0.0027, +0.0161] | 0.005 | 0.077 |
| bio_lin: msp sequence - image | mid | +0.0079 | [+0.0049, +0.0113] | <3e-04 | <3e-04 |
| bio_lin: msp sequence - image | far | +0.0094 | [+0.0051, +0.0143] | <3e-04 | <3e-04 |
| bio_lin: energy sequence - image | all | +0.0105 | [+0.0063, +0.0152] | <3e-04 | <3e-04 |
| bio_lin: energy sequence - image | near | +0.0032 | [-0.0017, +0.0083] | 0.200 | 0.998 |
| bio_lin: energy sequence - image | mid | +0.0127 | [+0.0081, +0.0178] | <3e-04 | <3e-04 |
| bio_lin: energy sequence - image | far | +0.0186 | [+0.0123, +0.0250] | <3e-04 | <3e-04 |
| bio_lin: energy+gres sequence - image | all | +0.0086 | [+0.0060, +0.0117] | <3e-04 | <3e-04 |
| bio_lin: energy+gres sequence - image | near | +0.0154 | [+0.0100, +0.0218] | <3e-04 | <3e-04 |
| bio_lin: energy+gres sequence - image | mid | +0.0050 | [+0.0027, +0.0074] | <3e-04 | <3e-04 |
| bio_lin: energy+gres sequence - image | far | +0.0032 | [+0.0010, +0.0055] | <3e-04 | <3e-04 |

### MCA_gres (8 tests)

| Comparison | Level | Delta | 95% CI | p | p Holm |
|---|---|---|---|---|---|
| gres: MCA - zero-shot (image) | all | +0.0034 | [+0.0021, +0.0047] | <3e-04 | <3e-04 |
| gres: MCA - zero-shot (sequence) | all | +0.0029 | [+0.0017, +0.0042] | <3e-04 | <3e-04 |
| gres: MCA - zero-shot (image) | near | +0.0044 | [+0.0023, +0.0066] | <3e-04 | <3e-04 |
| gres: MCA - zero-shot (sequence) | near | +0.0040 | [+0.0021, +0.0062] | <3e-04 | <3e-04 |
| gres: MCA - zero-shot (image) | mid | +0.0036 | [+0.0021, +0.0051] | <3e-04 | <3e-04 |
| gres: MCA - zero-shot (sequence) | mid | +0.0030 | [+0.0016, +0.0046] | <3e-04 | <3e-04 |
| gres: MCA - zero-shot (image) | far | +0.0016 | [+0.0006, +0.0029] | 0.002 | 0.004 |
| gres: MCA - zero-shot (sequence) | far | +0.0012 | [+0.0002, +0.0024] | 0.027 | 0.027 |

