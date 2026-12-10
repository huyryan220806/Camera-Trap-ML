# W4 review progress - 2026-10-23

Status: COMPLETE. Scope: review TV2 and TV3, including the delivered B3
checkpoint. No push, merge, model change, official training, or new Test
inference was performed. Unit tests include isolated synthetic smoke runs.

## Inputs

- TV2: origin/feat/baseline at 5fe9083; review checkout:
  C:/Users/loval/.codex/worktrees/review-tv2-week2/CameraTrapML (temporarily detached
  for review, now restored to feat/metadata-split at 4bcf85c).
- TV3: origin/feat/crop-classifier at 65b99b9; review checkout:
  C:/Users/loval/.codex/worktrees/review-tv3-week2/CameraTrapML (detached).
- Main workspace remains feat/demo at 254b40e. Preserve all existing untracked files.
- B3: outputs/tv3/b3/best_model.pt; SHA-256
  93ae48dd4b42fa6062daed3a9a1869d620bd7ba9e7ae2aa274085b061f76300b.
- B2 was moved by the user to outputs/tv3/b2/best_model.pt. Do not use the old
  outputs/tv3/best_model.pt location. First positive-control attempt failed
  before inference because that old path is absent; retry uses the new path.

## Completed

- Fetched origin; reviewed current branches.
- TV2 full suite: 347 tests PASS (68.363 seconds).
- TV3 full suite: 99 tests PASS (21.715 seconds).
- Fresh B3 CPU validation: 600 images / 680 crops; all 3400 train/val source
  hashes verified. Safe weights-only load, native/adapter logits delta 0.
- B3 reference reproducibility FAIL: two image predictions differ from the
  published report; CPU macro-F1 0.7410527051783586. Evidence is preserved in
  outputs/review_w4_2026-10-23/b3_validation/verification.json.
- No Test inference was performed. B3 checkpoint bytes were unchanged.

## Final outcome

- B2 fresh CPU validation PASS: F1 0.7454765175212033, accuracy
  0.7466666666666667; published confusion matrix/error records match.
- TV2 existing Test audit PASS: all 600 source hashes, 13 artifact hashes,
  predictions/journal/metrics/CM and 19 protected files unchanged since the
  pre-inference lock commit. 438/600 correct; F1 0.7263366903171361.
- TV2: no blocking issue found within the reviewed W4-02 scope.
- TV3: request changes for reproducibility/evidence, immutable error-analysis
  output and source verification, multi-box guidance and report corrections.
  B3 optional/excluded from Test; missing original provenance may be disclosed
  explicitly instead of retraining or fabricating an explanation.
- Final documents: TV2_REVIEW.md and TV3_REVIEW.md in this directory.
- Compact verification JSONs and both test logs copied into this directory.
- All required sessions completed. No training/evaluation process left running.
- TV2 worktree restored clean to feat/metadata-split; TV3 clean at reviewed
  detached 65b99b9; root remains feat/demo. Existing user changes preserved.
- Final remote head check: TV2 5fe9083, TV3 65b99b9, unchanged during review.

## Reproduction note

Validation uses verify_w4_checkpoints.py from the TV2 review checkout in a fresh
process. Its ROOT is overridden to the main workspace solely to reuse the
identical hash-locked manifests and downloaded source images. Imported source
comes from the reviewed checkout. Do not modify the verifier's comparison
tolerances or overwrite output directories. CPU only in this independent review.

The audit helper is outputs/review_w4_2026-10-23/audit_tv2_existing_test.py.
It checks stored Test evidence without model inference. It expects TV2's review
checkout at 5fe9083; that checkout has since been restored, so do not run it
against feat/metadata-split. Existing output is exclusive-create and preserved.
To continue after quota exhaustion, read the final reports and these results;
do not repeat completed inference or move branches without checking current state.

## Findings verified

- TV3 original B3 log/runtime/source commit and unrounded predictions are missing
  from the handoff; loading and a random tensor forward do not prove reproduction.
- TV3 decision line 102 incorrectly generalizes single-label benchmark aggregation
  to a multi-box/multi-species demo; preserve per-box top-3 outputs.
- TV3 decision line 26 repeats an incorrect B1 macro precision; frozen TV2 B1
  evidence has 0.574861036874385 (57.49 percent), not 56.88 percent.
- TV2 explicitly keeps B3 technical FAIL separate from the team's B2 selection.
  Its official Test evidence has 438/600 correct; independent audit completed.
