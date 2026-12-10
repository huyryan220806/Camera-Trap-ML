# Brief for the Antigravity agent: vocabulary residual (SWG-16 open-set)

You are working in `D:\VLU\261\ML\CameraTrapML`. Another reviewer (Claude) will review every file you write
before anything is used. Work carefully, keep the code small, and stop at the checkpoints below.

## Background (already done, do not redo)

- 16 known species (SWG camera traps, Vietnam/Laos). Unknown pool: 1,363 images of other species,
  levels near / mid / far. Crops and frozen features: `outputs/swg16_v1_1/` (`rows.json`,
  `features/speciesnet.npz` with `logits` (n, 2498) and `embedding`, `features/bioclip.npz` with
  `crop`, `context`, `features` (1024-d, BioCLIP 2.5 ViT-H/14 projected image embeddings)).
  SpeciesNet's 2,498 class names: `outputs/swg16_v1_1/features/speciesnet_labels.txt`
  (`uuid;class;order;family;genus;species;common name`).
- `scripts/osr16_eval.py` scored the test ONCE under `reports/osr16/PROTOCOL.json`. Our score
  "gres" = logsumexp(z[idx16]) - logsumexp(z_all) over SpeciesNet's 2498-way head reached AUROC
  0.978 (near 0.966).
- `scripts/osr16_analysis.py` showed why: SpeciesNet's top-1 already names 83.5% of the unknown
  animals. On the 225 unknown images it does not name, gres falls to 0.921. Reviewers will say gres
  only works because the vocabulary contains the unknown species.

## Goal

Test whether the "vocabulary residual" idea holds (a) when the unknown species are removed from the
vocabulary, and (b) with a second model whose vocabulary we build ourselves (BioCLIP 2.5 text tower).

## Part 1: vocabulary ablation for SpeciesNet gres (post-hoc analysis, test allowed)

This is an ablation of a frozen score with no tuning, so you may compute it on test directly.

1. Reuse `osr16_analysis.NAMED` / `accept_sets()` to get, for every unknown label, the SpeciesNet rows
   of that taxon. Build removal sets R, never removing any of the 16 known rows (`osr16_eval.sn_indices()`):
   - `R_species`: the union of the named rows of all unknown labels.
   - `R_genus`: every row sharing a genus with any unknown label's named taxa, plus R_species.
   - `R_family`: every row sharing a family with them, plus R_genus.
   - `R_random`: a control of random non-known rows of the same size as R_genus (5 seeds, report mean and range).
2. For each R, recompute gres for ALL crops (known and unknown) with those logits dropped from the
   denominator, aggregate to image and sequence level exactly as `osr16_analysis.Frame` does, and
   report AUROC all/near/mid/far with the same 4000-draw location bootstrap (`osr16_analysis.draws_like_eval`,
   `boot_auroc`). Also report the paired difference against the full-vocabulary gres.
3. Note in the report: dropping rows from the softmax does not remove what the backbone learned.

## Part 2: BioCLIP 2.5 vocabulary residual ("bgres") — validation only

1. Text embeddings: the local weights are `outputs/c24/bioclip25/weights/open_clip_model.safetensors`
   (+ `open_clip_config.json`, ViT-H-14; verify sha256 `ac2e37c2f89ef8e6b889176a9a3f418970ad9db15a218bd29e3321e95c46ae97`).
   Load only the text tower (keys not starting with `visual.`) plus `logit_scale`. RAM is limited
   (~10 GB free) and the GPU has 8 GB: fp16, small batches.
2. Vocabulary: every animal row of `speciesnet_labels.txt` (drop blank / human / vehicle / non-animal rows;
   list what you dropped). Prompt: BioCLIP's taxonomic format,
   `"a photo of Animalia Chordata <class> <order> <family> <genus> <species> with common name <common>."`
   with empty ranks skipped and words capitalised as BioCLIP expects. Fix the template before looking at
   any numbers; do not try several templates.
3. Image side: use the stored `bioclip.npz` `crop` embeddings (l2-normalise). Zero-shot logits =
   logit_scale * cosine. bgres = logsumexp(z[idx16]) - logsumexp(z_all), where idx16 are the rows of the
   16 known taxa (same as `sn_indices()`).
4. On VAL only (known images; no unknown images exist in val): report 16-way zero-shot accuracy, the
   distribution of bgres on correct vs wrong predictions, and the z-score statistics needed for a
   combination `bio_lin` score + bgres (standardised on val known crops, as in `osr16_eval.build`).
5. Build the same R_species / R_genus / R_family / R_random variants for bgres (the code path must exist;
   they will be scored on test later).
6. Write `--split test` so it REFUSES to run unless `reports/osr16/vocab/PROTOCOL_v2.json` exists and its
   SHA bindings match (copy the pattern of `osr16_eval.binding()` / `main()`). Do NOT create that file.
   Instead write `reports/osr16/vocab/PROTOCOL_v2.draft.json` listing: the script sha, inputs' sha,
   the prompt template, the vocabulary size, the scores to be reported, and hypotheses:
   - V1: bgres beats BioCLIP's best base score (maha++) on all levels.
   - V2: gres / bgres keep AUROC above the best non-vocabulary score after removing R_species.

## Rules

- Create only: `scripts/osr16_vocab.py`, `tests/test_osr16_vocab.py`, `reports/osr16/vocab/*`,
  `outputs/osr16_vocab/*`. Do not edit or delete any existing file. Do not touch `data/`,
  `outputs/swg16_v1_1/`, `reports/osr16/*.json`, `reports/osr16/*.md`.
- Do not score Part 2 on test. Do not use unknown images to choose anything.
- No git commit / push / branch changes. No package installs, no downloads, no network.
- Python: `.venv/Scripts/python.exe` (numpy, scipy, sklearn) for evaluation; for the BioCLIP text tower use
  `outputs/c14_20261122/env/Scripts/python.exe` (torch 2.6 cu124, open_clip). Import helpers from
  `scripts/osr16_eval.py` and `scripts/osr16_analysis.py` instead of copying them.
- Tests: small pytest checks (ablated gres equals manual logsumexp on a toy case; the guard refuses test).
  Run `.venv/Scripts/python.exe -m pytest -q tests/test_osr16_vocab.py tests/test_osr16_eval.py tests/test_osr16_analysis.py`.

## Checkpoint / deliverable

Stop when Part 1 results and Part 2 val results exist. Write `reports/osr16/vocab/AGENT_REPORT.md`:
what you ran (exact commands), the tables, anything that failed or that you were unsure about, and
the list of files you created. Do not claim anything you did not run.
