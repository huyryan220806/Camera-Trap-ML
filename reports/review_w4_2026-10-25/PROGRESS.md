# W4 TV3 re-review / TV4 conditional work - 2026-10-25

Status: review COMPLETE, TV3 still REQUIRES CHANGES. TV4 W4 NOT STARTED.
User requested TV3 review first; TV4 W4 may begin only after TV3 is OK.
Do not silently waive this condition. An asynchronous question asks whether
TV3 should fix the remaining issues or this assistant should fix them and
then continue TV4. No reply was received when this progress file was updated.

TV3 reviewed ref: origin/feat/crop-classifier at 4b4a691 (fetched Oct 25).
Review checkout: C:/Users/loval/.codex/worktrees/review-tv3-week2/CameraTrapML,
clean detached HEAD. Root stays on feat/demo 254b40e. Main moved remotely to
c6aee9f, merging TV2 W4 PR #7. No new push/merge is requested this turn.

The user's macro-F1 question was answered before tool work: 74.55 percent is
Validation, not a mandatory 90 percent target; B2 Test macro-F1 is 72.63 percent.
Quality should be judged by the intended use, split and per-class errors.

## Verified by source review so far

- TV3 fixed per-box demo guidance, score/threshold terminology, B1 precision,
  safe checkpoint loading and default overwrite rejection.
- New handoff snippet loads native backbone.* / classifier.1.* weights into
  bare torchvision ResNet18; expected state-dict mismatch.
- Reload compares rounded macro-F1 only, tolerance 0.01, logs success below
  this tolerance and only warns above it. No persistent reload evidence.
- Error-analysis source SHA checks remain opt-in; recorded manifest/provenance
  hashes are not compared with the locked expected hashes.
- B3 disclaimer now admits UNRESOLVED but attributes the mismatch to CPU/CUDA
  non-determinism without original runtime/prediction evidence establishing it.

## Final verification

- Full TV3 suite: 101/101 PASS, 26.076 seconds. Session 57246 completed.
- Actual B2 checkpoint fails the new bare ResNet18 handoff snippet. Same
  checkpoint loads successfully with the native B2CropClassifier wrapper.
- Synthetic control-flow probe reproduces false reload success for different
  confusion matrices and rounded F1 0.7410 vs 0.7411. A synthetic 0.02 F1
  degradation produces only a warning and a successful report return.
- Reload outcomes are not persisted in the exported report.
- Synthetic wrong-image-hash probe: default reader decodes it; explicit
  preflight rejects it. This verifies the remaining opt-in check gap.
- B2 and B3 bytes unchanged; no real validation forward rerun or Test forward.
- TV3 checkout clean, root feat/demo unchanged apart from this new review
  directory; earlier untracked user files preserved. No processes left running.
- Remote TV3 final check still 4b4a6919dde9ccecca60d07a2757c9a5b1331cbf.
- Final report: TV3_REVIEW.md. Evidence and logs are copied beside it.

## Resume

- Read TV3_REVIEW.md and the user's latest response before further actions.
- If authorized to fix TV3, preserve original evidence and checkpoint bytes;
  do not convert historical B3 FAIL into PASS. Re-review fixes before TV4.
- If TV3 will fix its own branch, wait for a new review request/updated commit.
- Do not rerun official Test, train B3, alter source reports/checkpoints, or
  modify TV4 until the user's condition is met or explicitly changed.
- Keep all earlier review folders and unrelated untracked files unchanged.
