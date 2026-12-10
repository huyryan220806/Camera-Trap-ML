# SWG-16 Vocabulary Residual — Agent Checkpoint Report

Status: **Stopped at checkpoint** after Part 1 (SpeciesNet `gres` post-hoc vocabulary ablation on test) and Part 2 (BioCLIP 2.5 `bgres` on **val only** + draft protocol).

- Part 2 was **not** scored on `test` or `osr`.
- `reports/osr16/vocab/PROTOCOL_v2.json` was **not** created (only `PROTOCOL_v2.draft.json` was written).
- No existing files were edited or deleted; no git commits/branch changes; no installs or downloads.

---

## 1. Exact Commands Run

```powershell
# 1. Verify BioCLIP 2.5 weights SHA-256 directly
.venv/Scripts/python.exe -c "import hashlib, time; from pathlib import Path; ..."
# -> ac2e37c2f89ef8e6b889176a9a3f418970ad9db15a218bd29e3321e95c46ae97 (match: True)

# 2. Encode the 2,495 animal rows of speciesnet_labels.txt with BioCLIP 2.5 text tower (CUDA fp16, batch_size=64)
outputs/c14_20261122/env/Scripts/python.exe scripts/osr16_vocab.py encode-text --batch-size 64
# -> exit 0 (29s); saved outputs/osr16_vocab/bioclip_text.npz (2495, 1024) & bioclip_text.json

# 3. Part 1: SpeciesNet gres vocabulary ablation on test+osr (4,000 paired location bootstrap draws)
.venv/Scripts/python.exe scripts/osr16_vocab.py part1 --boot 4000
# -> exit 0 (46s); saved reports/osr16/vocab/part1_sn_ablation.json

# 4. Part 2: BioCLIP 2.5 bgres on VAL only + PROTOCOL_v2.draft.json
.venv/Scripts/python.exe scripts/osr16_vocab.py part2 --split val
# -> exit 0 (2m49s); saved reports/osr16/vocab/part2_bioclip_val.json & PROTOCOL_v2.draft.json

# 5. Pytest checks (includes manual logsumexp toy check and CLI refusal of --split test)
.venv/Scripts/python.exe -m pytest -q tests/test_osr16_vocab.py tests/test_osr16_eval.py tests/test_osr16_analysis.py
# -> exit 0: 11 passed in 8.37s
```

---

## 2. Part 1: SpeciesNet `gres` Vocabulary Ablation (Post-hoc on Test)

Source: `reports/osr16/vocab/part1_sn_ablation.json`. Known test: 1,440 images; unknown pool: 1,363 images (near/mid/far). Bootstrap: 4,000 paired location draws (`osr16_analysis.draws_like_eval`, seed 43).

- **Cross-check**: Full-vocabulary `gres` reproduced `reports/osr16/osr16_test.json` (`sn_zs`, `gres`) point AUROCs and 4,000-draw CIs to `< 1e-12` at both image and sequence levels.
- **Removal set sizes** (out of 2,498 rows; the 16 known rows from `osr16_eval.sn_indices()` are never removed):
  - `R_species`: **1,425** dropped (1,073 kept) — driven heavily by `unidentified_bird` having rule `("class", "aves")` in `osr16_analysis.NAMED` (**1,356** non-known Aves rows + **69** non-Aves rows).
  - `R_genus`: **1,463** dropped (1,035 kept) — 1,356 non-known Aves + 107 non-Aves.
  - `R_family`: **1,758** dropped (740 kept) — 1,356 non-known Aves + 402 non-Aves.
  - `R_random`: **1,463** random non-known rows (same size as `R_genus`), 5 seeds (`43, 44, 45, 46, 47`).

> **Important methodological caveat:** Dropping rows from the 2,498-way softmax denominator does **not** remove what the SpeciesNet backbone learned during training (its representation and the 16 known logits still reflect pretraining on those taxa).

### Image-level AUROC (95% location bootstrap CI) and FPR95

| Variant | Dropped | All | Near | Mid | Far | FPR95 (all) |
|---|---|---|---|---|---|---|
| `full` | 0 | 0.978 [0.971, 0.983] | 0.966 [0.954, 0.975] | 0.982 [0.975, 0.988] | 0.989 [0.985, 0.993] | 0.138 |
| `R_species` | 1,425 | 0.912 [0.895, 0.927] | 0.854 [0.826, 0.880] | 0.955 [0.943, 0.965] | 0.946 [0.933, 0.959] | 0.548 |
| `R_genus` | 1,463 | 0.905 [0.885, 0.922] | 0.835 [0.801, 0.868] | 0.955 [0.943, 0.965] | 0.947 [0.934, 0.959] | 0.552 |
| `R_family` | 1,758 | 0.900 [0.880, 0.917] | 0.827 [0.794, 0.856] | 0.951 [0.939, 0.962] | 0.945 [0.932, 0.958] | 0.632 |
| `R_random` (5 seeds, mean [min..max]) | 1,463 | 0.957 [0.949..0.968] | 0.936 [0.897..0.968] | 0.958 [0.934..0.989] | 0.985 [0.970..0.995] | 0.259 [0.177..0.339] |

*(Reference from `reports/osr16/RESULTS.md`, image level: `sn_zs energy` best base = All `0.932`, Near `0.903`, Mid `0.920`, Far `0.987`, FPR95 `0.466`.)*

### Image-level paired difference vs `full` (`R - full`)

| Comparison | All (CI, p) | Near (CI, p) | Mid (CI, p) | Far (CI, p) |
|---|---|---|---|---|
| `R_species - full` | -0.0655 [-0.0777, -0.0545] (<3e-04) | -0.1121 [-0.1353, -0.0914] (<3e-04) | -0.0268 [-0.0338, -0.0204] (<3e-04) | -0.0431 [-0.0538, -0.0332] (<3e-04) |
| `R_genus - full` | -0.0726 [-0.0869, -0.0597] (<3e-04) | -0.1306 [-0.1576, -0.1041] (<3e-04) | -0.0267 [-0.0338, -0.0201] (<3e-04) | -0.0420 [-0.0524, -0.0324] (<3e-04) |
| `R_family - full` | -0.0778 [-0.0921, -0.0651] (<3e-04) | -0.1387 [-0.1633, -0.1165] (<3e-04) | -0.0310 [-0.0390, -0.0239] (<3e-04) | -0.0441 [-0.0550, -0.0334] (<3e-04) |
| `R_random - full` (mean [min..max]) | -0.0210 [-0.0290..-0.0100] | -0.0300 [-0.0688..+0.0019] | -0.0241 [-0.0480..+0.0069] | -0.0044 [-0.0198..+0.0057] |

### Sequence-level AUROC (95% location bootstrap CI) and FPR95

| Variant | Dropped | All | Near | Mid | Far | FPR95 (all) |
|---|---|---|---|---|---|---|
| `full` | 0 | 0.982 [0.976, 0.987] | 0.973 [0.962, 0.981] | 0.985 [0.978, 0.990] | 0.992 [0.987, 0.995] | 0.098 |
| `R_species` | 1,425 | 0.916 [0.899, 0.932] | 0.857 [0.829, 0.884] | 0.960 [0.947, 0.970] | 0.951 [0.937, 0.963] | 0.497 |
| `R_genus` | 1,463 | 0.908 [0.888, 0.926] | 0.837 [0.802, 0.870] | 0.960 [0.947, 0.970] | 0.952 [0.938, 0.964] | 0.504 |
| `R_family` | 1,758 | 0.901 [0.880, 0.919] | 0.825 [0.791, 0.855] | 0.954 [0.941, 0.965] | 0.948 [0.934, 0.961] | 0.590 |
| `R_random` (5 seeds, mean [min..max]) | 1,463 | 0.960 [0.951..0.972] | 0.941 [0.901..0.975] | 0.959 [0.933..0.991] | 0.988 [0.973..0.996] | 0.229 [0.151..0.301] |

*(Reference from `reports/osr16/RESULTS.md`, sequence level: `sn_zs energy` best base = All `0.942`, Near `0.916`, Mid `0.931`, Far `0.990`, FPR95 `0.425`.)*

### Sequence-level paired difference vs `full` (`R - full`)

| Comparison | All (CI, p) | Near (CI, p) | Mid (CI, p) | Far (CI, p) |
|---|---|---|---|---|
| `R_species - full` | -0.0656 [-0.0791, -0.0535] (<3e-04) | -0.1153 [-0.1402, -0.0933] (<3e-04) | -0.0252 [-0.0330, -0.0185] (<3e-04) | -0.0406 [-0.0529, -0.0298] (<3e-04) |
| `R_genus - full` | -0.0736 [-0.0897, -0.0595] (<3e-04) | -0.1359 [-0.1647, -0.1078] (<3e-04) | -0.0252 [-0.0328, -0.0184] (<3e-04) | -0.0399 [-0.0519, -0.0293] (<3e-04) |
| `R_family - full` | -0.0811 [-0.0974, -0.0668] (<3e-04) | -0.1477 [-0.1752, -0.1234] (<3e-04) | -0.0308 [-0.0397, -0.0228] (<3e-04) | -0.0434 [-0.0565, -0.0317] (<3e-04) |
| `R_random - full` (mean [min..max]) | -0.0221 [-0.0308..-0.0102] | -0.0319 [-0.0722..+0.0021] | -0.0255 [-0.0516..+0.0067] | -0.0040 [-0.0187..+0.0047] |

**Takeaway on Part 1:** Removing the targeted unknown taxa (`R_species`) reduces SpeciesNet `gres` by **-0.0655** overall (image `0.978 -> 0.912`, sequence `0.982 -> 0.916`) and **-0.1121** on near unknowns (`0.966 -> 0.854`), roughly 3× the random-removal control drop (`-0.0210` mean across 5 seeds). After `R_species`, `gres` falls below `sn_zs energy` on All (`0.912` vs `0.932`), Near (`0.854` vs `0.903`), and Far (`0.946` vs `0.987`, where removing all 1,356 non-known Aves leaves only `silver_pheasant`), while staying above `sn_zs energy` on Mid (`0.955` vs `0.920`).

---

## 3. Part 2: BioCLIP 2.5 Vocabulary Residual (`bgres`) — Validation Only

Source: `outputs/osr16_vocab/bioclip_text.json`, `reports/osr16/vocab/part2_bioclip_val.json`, and `reports/osr16/vocab/PROTOCOL_v2.draft.json`.

### Weights, Vocabulary, Dropped Rows, and Prompt Template

- **Weights**: `outputs/c24/bioclip25/weights/open_clip_model.safetensors`, verified SHA-256 `ac2e37c2f89ef8e6b889176a9a3f418970ad9db15a218bd29e3321e95c46ae97`. Loaded text tower only (293 non-visual tensors) in fp16 on CUDA + `logit_scale = exp(4.59375) = 98.864478`.
- **Vocabulary**: **2,495** animal rows kept from `speciesnet_labels.txt` (2,498 total); **3 rows dropped**:
  1. Row `916`: `990ae9dd-7a59-4344-afcb-1b7b21368000;mammalia;primates;hominidae;homo;sapiens;human` (human)
  2. Row `1683`: `e2895ed5-780b-48f6-8a11-9e27cb594511;;;;;;vehicle` (non-animal / empty taxonomy)
  3. Row `2246`: `f1856211-cfb7-4a5b-9158-c0f72fd09ee6;;;;;;blank` (non-animal / empty taxonomy)
- **Fixed prompt template** (chosen before inspecting any numbers; single template only):
  `a photo of Animalia <Phylum> <Class> <Order> <Family> <Genus> <species> with common name <common>.`
  - Empty ranks skipped; Kingdom..Genus capitalized, species epithet lowercase; `" with common name <common>"` omitted on the 4 rows with empty common name (rows 59, 345, 1473, 1953).
  - Phylum is `Chordata` for all 2,487 vertebrate rows (`mammalia`, `aves`, `reptilia`, `amphibia`), `Arthropoda` for 7 arthropod rows (`arachnida`, `insecta`, `diplopoda`, `malacostraca`), and `Mollusca` for 1 mollusc row (`gastropoda`).
- **Image embeddings**: `outputs/swg16_v1_1/features/bioclip.npz['crop']` (L2-normalized). `bio_lin` uses `bioclip.npz['features']` identically to `osr16_eval.py` (val `C = 0.001`, `T = 0.656319`, image acc `0.7708`, seq acc `0.8014` — verified exact match to `reports/osr16/osr16_val.json`).

### 16-Way Zero-Shot Accuracy on VAL (`n = 1,440` known images / `1,566` known crops)

| Level | Acc (raw `softmax(z16)`) | Macro-F1 (raw) | Acc (`T`-scaled, `T=3.546`) | Macro-F1 (`T`-scaled) | Top-1 over all 2,495 | Top-1 in known-16 |
|---|---|---|---|---|---|---|
| Crop (`n=1,566`) | 0.4783 | 0.4813 | 0.4783 | 0.4813 | 0.1552 | — |
| Image (`n=1,440`) | 0.4840 | 0.4921 | 0.4861 | 0.4939 | 0.1597 | 0.1778 |
| Sequence (`n=1,440`) | 0.5118 | 0.5200 | 0.5201 | 0.5289 | — | — |

### `bgres` Distribution on VAL Known Predictions (Correct vs Wrong 16-way Zero-Shot)

| Level | Subset | n | Mean | Std | q05 | q25 | Median | q75 | q95 | Median `exp(bgres)` | Correct-vs-Wrong AUROC | AURC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Crop | All | 1,566 | -4.892 | 3.296 | -10.016 | -7.112 | -5.013 | -2.256 | -0.016 | 0.0067 | 0.7403 | 0.3055 |
| Crop | Correct | 749 | -3.552 | 3.311 | -9.512 | -5.889 | -2.887 | -0.493 | -0.002 | 0.0558 | — | — |
| Crop | Wrong | 817 | -6.121 | 2.759 | -10.346 | -7.684 | -6.098 | -4.468 | -1.600 | 0.0022 | — | — |
| Image | All | 1,440 | -4.905 | 3.245 | -9.917 | -7.095 | -4.986 | -2.375 | -0.030 | 0.0068 | 0.7338 | 0.3052 |
| Image | Correct | 697 | -3.635 | 3.254 | -9.464 | -5.890 | -3.155 | -0.598 | -0.002 | 0.0426 | — | — |
| Image | Wrong | 743 | -6.095 | 2.747 | -10.118 | -7.630 | -6.037 | -4.466 | -1.629 | 0.0024 | — | — |
| Sequence | All | 1,440 | -4.905 | 3.084 | -9.805 | -6.862 | -5.063 | -2.590 | -0.053 | 0.0063 | 0.7329 | 0.2828 |
| Sequence | Correct | 737 | -3.763 | 3.133 | -9.558 | -5.865 | -3.255 | -1.018 | -0.005 | 0.0386 | — | — |
| Sequence | Wrong | 703 | -6.101 | 2.529 | -9.966 | -7.454 | -6.035 | -4.594 | -2.062 | 0.0024 | — | — |

### VAL Known-Crop Z-Score Statistics for `bio_lin` + `bgres` Combinations

Standardized on all 1,566 val known crops (`mean`, `std` with `ddof=0`, identical to `osr16_eval.build()`):

| Score | Val Crop Mean | Val Crop Std | Val Image AURC (`bio_lin`) | Val Seq AURC (`bio_lin`) |
|---|---|---|---|---|
| `bio_lin:msp` | 0.749062 | 0.269695 | 0.0515 | 0.0444 |
| `bio_lin:maxlogit` | 7.153049 | 3.251180 | 0.0629 | 0.0545 |
| `bio_lin:energy` | 7.535503 | 2.863229 | 0.0664 | 0.0575 |
| `bio_lin:negent` | -0.770552 | 0.772294 | 0.0532 | 0.0461 |
| `bio_lin:maha++` | -1013.049529 | 441.205336 | 0.1148 | 0.1054 |
| `bio_lin:knn` | 0.806266 | 0.049470 | 0.2231 | 0.1981 |
| `bio_lin:nnguide` | 70.704543 | 36.172465 | 0.0686 | 0.0594 |
| `bio_lin:vim` | 0.330647 | 1.830602 | 0.0716 | 0.0625 |
| `bgres` (full, 0 dropped) | -4.892388 | 3.295899 | 0.1183 | 0.1007 |
| `bio_lin:msp+bgres` | — | — | 0.0619 | 0.0523 |
| `bio_lin:energy+bgres` | — | — | 0.0773 | 0.0658 |
| `bio_lin:knn+bgres` | — | — | 0.1435 | 0.1261 |
| `bio_lin:maha+++bgres` | — | — | 0.1014 | 0.0889 |
| `bio_lin:vim+bgres` | — | — | 0.0806 | 0.0691 |

### `bgres` Ablation Variants Verified on VAL Known Crops/Images

| Variant | Dropped (of 2,495) | Val Crop Mean | Val Crop Std | Val Image Median | Val Image Median `exp(bgres)` |
|---|---|---|---|---|---|
| `full` | 0 | -4.892 | 3.296 | -4.986 | 0.0068 |
| `R_species` | 1,425 | -4.672 | 3.229 | -4.751 | 0.0086 |
| `R_genus` | 1,463 | -4.456 | 3.272 | -4.494 | 0.0112 |
| `R_family` | 1,758 | -3.845 | 3.204 | -3.740 | 0.0237 |
| `R_random` (5 seeds range) | 1,463 | -3.835..-3.650 | 2.939..3.063 | -3.670..-3.299 | 0.0255..0.0369 |

---

## 4. Notes, Edge Cases, and Items Flagged for Reviewer

1. **Effect of `unidentified_bird` on `R_species` / `R_genus` / `R_family`**: Because `osr16_analysis.NAMED["unidentified_bird"]` is `[("class", "aves")]`, the literal union of named rows removes all 1,356 non-known Aves rows (leaving only known class `silver_pheasant` among birds), making `|R_species| = 1,425` (57% of the vocabulary) and `|R_genus| = 1,463`. That is why `far` (all birds) drops from `0.989 -> 0.946` under `R_species`, and why `R_random` drops 1,463 rows. Worth noting in the paper alongside the Part 1 table.
2. **Invertebrate phylum & empty common names in BioCLIP prompts**: `speciesnet_labels.txt` contains 8 invertebrate animal rows (7 Arthropoda, 1 Mollusca) and 4 rows with empty common names (`hylomyscus stella`, `alophoixus bres`, `lophura inornata`, `crypturellus cinnamomeus`). Rather than labeling spiders/insects/snails as `Chordata` or producing `"with common name ."`, `format_prompt()` uses their true phylum (`Arthropoda` / `Mollusca`, with `Chordata` for all 2,487 vertebrate rows) and omits `" with common name ..."` when the common name is empty. Also note that `open_clip`'s `SimpleTokenizer` lowercases all input text anyway; capitalization still follows BioCLIP convention (`Animalia Chordata Mammalia ... Muntiacus vuquangensis`).
3. **Three duplicate taxonomy tuples in `speciesnet_labels.txt`**: Rows `(280, 1225)` (`copsychus malabaricus`), `(468, 1964)` (`artiodactyla order`), and `(1654, 2370)` (`ardea alba`) have distinct UUIDs but identical taxonomy+common-name strings. All 2,495 animal rows were kept 1-to-1 with `speciesnet_labels.txt` (none are in the 16 known classes).
4. **Sharp BioCLIP `logit_scale` (`98.86`)**: `bgres` uses raw `logit_scale * cosine` (following the brief literally, parallel to `gres` using raw `sn_logits`). On val known images this yields low absolute 16-class mass (`median exp(bgres) = 0.0068`, `T_bio_zs = 3.546`), though `bgres` still strongly ranks correct over wrong val predictions (AUROC `0.734`). Reviewer should confirm before locking `PROTOCOL_v2.json` that raw `logit_scale` is desired (no tuning was performed).
5. **Minor runtime notes (no failures)**:
   - Constructing `_build_text_tower` on `torch.device("meta")` leaves the non-persistent buffer `attn_mask` on `meta`; materialized via `text_tower.build_causal_mask().half()` (verified fp16 vs fp32 cosine similarity `>= 0.9999986` on 5 test prompts, peak VRAM `728.5 MB`).
   - `part2 --split val` took `2m49s` because `osr16_eval.fit_lr` sweeps all 9 `C` values on 1024-d BioCLIP features.
   - `pytest` exited 0 (`11 passed in 8.37s`) with a benign Windows `pyreadline3` teardown message on interpreter exit.

---

## 5. Files Created

- `scripts/osr16_vocab.py` (SHA-256: `68d7a7e5d70a3c53ec85bdf53ec0044a03b47deec274813e8b85a972937db628`)
- `tests/test_osr16_vocab.py`
- `outputs/osr16_vocab/bioclip_text.npz` (SHA-256: `4f07bba513533544464ac22c139927079bd05919567e2619dced53f92067d9b9`)
- `outputs/osr16_vocab/bioclip_text.json` (SHA-256: `455cf5ac3aa72ab68d40dbe09d6ab8f1997ef892cd6088b6e02379ada041fb8e`)
- `reports/osr16/vocab/part1_sn_ablation.json`
- `reports/osr16/vocab/part2_bioclip_val.json`
- `reports/osr16/vocab/PROTOCOL_v2.draft.json`
- `reports/osr16/vocab/AGENT_REPORT.md`
