# V13.3.13 progress

## Current checkpoint

Configuration H is the experimental path. The independent photographic review
rejected frozen Arm D for acceptance despite improvements in hair ownership,
dress leakage and the collar wedge. The current joint-ownership follow-up
preserves A and D from `dfafd2e9f2e40c61881f2c5c30644a9a22cf23db`.
The exact new Git checkpoint, changes relative to D, effective flags, file
hashes, and model weight checksums appear in the evidence archive provenance.
The archive is `V13_3_13_JOINT_OWNERSHIP_EVIDENCE.zip`.

- **Accepted PA_04 alignment.** The verified crop and Lanczos resize replay
  the processing photo exactly. Approved masks serve only provisional
  evaluation. Ambiguous, contested and unlabelled pixels are excluded.
  [Alignment report](V13_3_13_ANNOTATION_ALIGNMENT_REPORT.md)
- **Neck alpha correction implemented and verified.** Complementary coverage
  uses Porter-Duff opacity and is applied under the existing Configuration H
  opt-in. The follow-up leaves it intact.
  [Alpha verification](V13_3_13_ALPHA_MATHEMATICAL_VERIFICATION_REPORT.md)
- **Ownership attribution complete.** Frozen D removes 839 evaluated
  dress pixels from majority joint alpha, while 1,559 switch from a
  hair-containing claim to accessory-only ownership.
  [Transition report](V13_3_13_OWNERSHIP_TRANSITION_REPORT.md)
- **Partial bow recovery.** The combined arm restores 558 evaluated bow
  pixels versus D and loses nine. Coverage reaches 68.30%, still below A's
  72.28%. Dress leakage rises from 1.33% to 1.37% versus D. The residual wedge
  count stays at 449 and the photos still show holes and fragments.
  [Rendered coverage report](V13_3_13_BOW_RENDERED_COVERAGE_REPORT.md)
- **Quality and runtime.** The combined arm measures 95.20% hair precision,
  96.51% hair recall and 0.99374 face cosine, at about 183 ms ownership and
  alpha preparation. The face and overhead targets pass. Hair, bow,
  garment leakage and visible artifact targets remain open. All 47 focused
  tests pass, including the checked fixtures and the new ownership regressions.
  [Joint ownership report](V13_3_13_JOINT_OWNERSHIP_REPORT.md)

## Historical work and unresolved gates

| Historical checkpoint or result | Status |
|---|---|
| `b6b62bf` and `e3d88e3` | Earlier baseline and canonical-segmentation evidence preserved. The tested canonical configurations were rejected. |
| Accessory discovery, partitioning and boundary refinement | Implemented experimentally. The older discovery-only checked garment failures still bypass the new staged fix. |
| Collar validator and pixel accounting | Conservation and partial visible collar checks were verified. Landmark completeness and photographic gates remain open. |
| Alpha and DPI correction | Porter-Duff coverage and output DPI work are implemented and independently documented. |
| Corrected transformation suite, 7/10 | Historical result. Translation instability and crop-shift failures remain open; this follow-up did not rerun that suite. |
| `dfafd2e` and the first hair ownership ablation | Frozen reference. Improved leakage and identity, reduced rendered bow coverage, rejected by photographic review. |

No production flag was promoted. The six frozen cases and the separate
performance worktree were left untouched. The joint ownership photographs
are submitted for independent review.
