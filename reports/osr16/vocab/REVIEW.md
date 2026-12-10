# Review of the Antigravity checkpoint (2026-12-10)

Reviewer: Claude. Agent: Antigravity, Gemini 4 Neon (Extra High). Brief:
docs/plans/2026-12-09-antigravity-brief-vocab-residual.md.

## Verified

- Rules kept: only new files were created, no tracked file was changed, PROTOCOL_v2.json does not exist,
  and Part 2 was not scored on test.
- `pytest tests/test_osr16_vocab.py tests/test_osr16_eval.py tests/test_osr16_analysis.py`: 11 passed (re-run by the reviewer).
- Part 1 numbers reproduced independently: R_species AUROC 0.9121 overall, 0.8538 near (same as part1_sn_ablation.json).
- The full-vocabulary gres reproduces osr16_test.json, and the agent checks this inside its script.

## Design problem (the reviewer's brief caused it, and the agent flagged it)

R_species/R_genus/R_family contain all 1,356 non-known bird rows because `NAMED["unidentified_bird"]`
is the whole class Aves, so the pooled sets measure "delete almost all birds" as much as "delete the
unknown species". The R_random control (1,463 rows, which is 59% of the vocabulary) inherits the same scale.

Reviewer check with a cleaner design: for each unknown label, drop only its own genus/group rows (2 to 86 rows,
except birds) and score only that label's images against all known test images (n-weighted mean AUROC):

| Level | energy (16 logits) | gres, full vocab | gres, own genus removed | energy + gres (own removed) |
|---|---|---|---|---|
| near | 0.903 | 0.966 | 0.857 | 0.895 |
| mid | 0.920 | 0.982 | 0.953 | 0.948 |
| far | 0.987 | 0.989 | 0.955 | 0.969 |
| all | 0.932 | 0.978 | 0.915 | 0.932 |

The conclusion is the same as the agent's pooled table. Once the vocabulary no longer contains the unknown's own
genus, gres is below energy on near and far unknowns and helps only on mid unknowns, whose non-known relatives
(other rodents) are still in the vocabulary. It collapses where the only close relatives left in the vocabulary
are known classes: red muntjac 0.867 -> 0.549, hog badger 0.910 -> 0.468, assam/rhesus macaque 0.936 -> 0.654.

## Part 2 (BioCLIP bgres, val only)

- The 16-way zero-shot accuracy on val is only 0.484 (top-1 over 2,495 names: 0.160). bgres ranks correct above
  wrong predictions with AUROC 0.734. This is weak enough that a test run is not justified yet.
- Before any lock: run a val pseudo-open-set check (hold out some known classes as pseudo-unknowns, with the numerator
  over the remaining classes) for both gres and bgres, so a choice can be made without touching test.
- The use of the raw logit_scale (98.9) is accepted as fixed; it was not tuned.

## Status

Accepted as an analysis checkpoint. PROTOCOL_v2 has not been locked.
