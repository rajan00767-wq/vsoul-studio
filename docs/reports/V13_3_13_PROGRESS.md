# V13.3.13 progress

## Current offline quality ceiling

The independent review rejected Recovery and Combined for production.
The diagnostic checkpoint preserves all existing H arms and adds a separate
offline-only PA_04 script. R0 and R1 reproduce frozen D and Recovery
byte for byte. R2–R4 are diagnostic label substitutions, with accepted
annotations used only inside explicitly evaluated pixels.

R4 renders all 14,427 evaluated bow pixels with majority joint alpha.
It eliminates measured dress and wedge retention in the scored domains,
while narrow excluded boundaries still show retained old source. The bow
interior photographs isolate automatic discovery as the leading bottleneck.
The broadest archived proposal union misses 3,633 evaluated bow pixels.
Current architecture direction is localized discovery of missing loop and tail
fabric, plus a separate review of the inherited matte and collar handoff.
No new ownership rule, model, production flag or diffusion pass was added.

- [Diagnostic quality ceiling](V13_3_13_DIAGNOSTIC_QUALITY_CEILING_REPORT.md)
- [Automatic evidence coverage](V13_3_13_AUTOMATIC_EVIDENCE_COVERAGE_REPORT.md)

The Git checkpoint, input and output hashes, and repository diff are in
`V13_3_13_QUALITY_CEILING_EVIDENCE.zip`. All 47 focused regressions passed.
No remaining frozen case was run.

## Previous joint ownership checkpoint

Configuration H is the experimental path. The independent photographic review
rejected frozen Arm D for acceptance despite improvements in hair ownership,
dress leakage and the collar wedge. The joint-ownership follow-up
preserves A and D from `dfafd2e9f2e40c61881f2c5c30644a9a22cf23db`.
That Git checkpoint, changes relative to D, effective flags, file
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

## Localized automatic accessory benchmark

The independent review authorized a benchmark-only test of official SAM 2.1
Tiny. The isolated Windows run measured 379 ms median warm S2 segmentation.
S2 brought PA_04 rendered bow coverage from 68.33% to 89.33% and dress leakage
from 1.38% to 0.246%, while leaving visible bow holes and missing the accuracy
and leakage gates. The non-frozen no-bow portrait also triggered false masks.
The benchmark is complete and SAM remains outside the application.

- [SAM 2.1 Tiny feasibility](V13_3_13_SAM2_FEASIBILITY_REPORT.md)
- [Localized accessory benchmark](V13_3_13_LOCALIZED_ACCESSORY_BENCHMARK_REPORT.md)
- [Automatic prompt generation](V13_3_13_AUTOMATIC_PROMPT_GENERATION_REPORT.md)

The archive is V13_3_13_ACCESSORY_EXTRACTION_BENCHMARK.zip. All 47 focused
regressions passed. The six frozen production cases, cached PA_04 inputs,
application dependencies and performance worktree were preserved.

## Accessory presence and prompt reliability

The isolated follow-up preserves frozen S2 and R4. P2 suppresses all seven
PA_16 false candidate regions and retains both visible PA_13 bows.
It renders 99.13% of the evaluated PA_04 bow, with 0.133% original dress
leakage and a 452 ms warm segmentation stage sum. The checked-garment
negative still leaks and six synthetic positive fixtures abstain without
a mask. P3's validated negative prompts reduce rendered coverage to
68.83%, so P4 was left unrun. The PA_13 legacy exception now has a
model-free reproduction and an opt-in scalar fix with parity on PA_04/16.

- [Presence benchmark](V13_3_13_ACCESSORY_PRESENCE_REPORT.md)
- [SAM prompt failure](V13_3_13_SAM_PROMPT_FAILURE_REPORT.md)
- [Legacy extractor regression](https://github.com/rajan00767-wq/vsoul-studio/blob/56bf600b1a8b3a7bc38ef6ab36af5f8d199ace14/V13_3_13_LEGACY_EXTRACTOR_REGRESSION_REPORT.md)

See V13_3_13_ACCESSORY_PRESENCE_EVIDENCE.zip for the checkpoint, photographs,
per-region scores, single-negative ablations and 50 passing regression tests.
No default or application flags were changed. The six frozen cases and the
performance worktree were left untouched.

## P2 stabilization and hairline replay

Frozen P0, P1 and P2 replay byte for byte. Accessory rejection exposed a
source coverage dependency. Independent scalp ownership restores 1,450
source-supported regression pixels and removes the prominent forehead lines.
The raw P2 mask and 99.13% rendered bow coverage are preserved. The targeted
dress pass reaches 0.094% leakage. The 341-pixel wedge and 154 unsupported
boundary trace pixels remain under review, and hair accuracy is below target.
The six positive fixture abstentions and checked negative were inspected
without changing presence rules. All 56 focused tests passed.

- [Hairline attribution](https://github.com/rajan00767-wq/vsoul-studio/blob/56bf600b1a8b3a7bc38ef6ab36af5f8d199ace14/V13_3_13_HAIRLINE_REGRESSION_REPORT.md)
- [P0 parity](V13_3_13_P0_REPLAY_PARITY_REPORT.md)
- [P2 stabilization](V13_3_13_P2_STABILIZATION_REPORT.md)
- [Fixture diagnosis](V13_3_13_PRESENCE_GENERALIZATION_REPORT.md)

V13_3_13_P2_STABILIZATION_EVIDENCE.zip contains the offline checkpoint, full
photographs, RGB/alpha traces, fixture overlays and hashes. No production
flag, P2 inputs, SAM prompts or annotation changed. No frozen case was run.

## Final PA_04 offline stabilization and ten-case validation

The final anatomy pass physically unmixed 143 supported hair-edge pixels
while retaining all layer alphas, frozen P2 and 99.13% rendered bow
coverage. Dress leakage remains 0.094% and facial similarity is .99339.
The disputed 341 wedge pixels and 154 unsupported outer pixels were
audited without erasing braid or inventing anatomy.

Independent generalization gives one split-fixture recovery with grouping,
and removes the checked negative with the textile probe while preserving
the checked bow. The attachment-pathway probe admits a false region on
PA_13. The ten historical transformations give 1/10 with unchanged gates.
Mirror and translation fail end-to-end before SAM because presence rejects
the bow. Crop-shift photos reach the final valid row while canvas-based
bottom gates still fail on padding. All 58 focused tests passed.

- [Final anatomy](V13_3_13_FINAL_ANATOMY_REPORT.md)
- [Wedge boundary](V13_3_13_WEDGE_BOUNDARY_REPORT.md)
- [Limited generalization](V13_3_13_GENERALIZATION_FINAL_REPORT.md)
- [Transformation validation](V13_3_13_TRANSFORMATION_VALIDATION_REPORT.md)

The evidence archive is V13_3_13_FINAL_QUALITY_EVIDENCE.zip. Configuration H
remains experimental. Production flags, the raw PA_04 SAM mask, the
Porter-Duff solver and the six frozen cases were preserved.

## Transformation robustness and quality freeze

The two failed end-to-end presence cases were isolated to parser garment
consensus at the bow footprint and its outer ring. The selected experimental
presence check restores mirror and translation detection while preserving the
raw baseline SAM mask, both PA_13 bow regions, and zero PA_16 accessories.
The combined B+C experiment recovers the split fixture and eliminates the
checked-garment false positive. A broader garment-veto change admitted a
PA_16 false positive and was rejected.

The sampled-domain geometry check clears the two crop-shift padding defects
and still rejects internal foreground gaps. Each of the ten photos was
saved with historical and corrected gate results. The end-to-end runs
still fail legacy object expectations. The strict halo gate and reduced
translated bow area remain review failures. The final baseline photograph
remains the offline reference. Production acceptance stays rejected.

- [Presence root cause](V13_3_13_TRANSFORM_PRESENCE_ROOT_CAUSE_REPORT.md)
- [Transformation results and RGB evidence](V13_3_13_TRANSFORM_ROBUSTNESS_REPORT.md)
- [Sampled geometry checks](V13_3_13_VALID_DOMAIN_VALIDATOR_REPORT.md)
- [Combined generalization](V13_3_13_COMBINED_GENERALIZATION_REPORT.md)

The ten photographs, aligned parser comparisons, tests and validator
evidence are in V13_3_13_TRANSFORMATION_ROBUSTNESS_EVIDENCE.zip. No
production defaults changed and the six frozen cases remain unrun.

## Final transformation mask stabilization

The two bounded local segmentation rounds restored the mirror alternative
to 95.92% IoU and reduced the dress claim on its vest from 2,992 to 44
pixels. Translation remains at 75.84% in the reviewed output. Almost all
of its reference loss occurs before ownership, and tested prompt changes
are unstable. A universal 90% IoU is still unresolved. The local
alternatives remain evidence for review and the complete delivery keeps
the ten reproduced control photographs. The original and sampled quality
verdicts remain 1/10.

The independent accessory check distinguishes missing fabric from wrong
legacy object expectations, and its zero-garment trial is too strict for
the frozen baseline. Halo attribution identifies a low-source-matte cohort
with high delivered coverage and no extra safely unmixed bright pixels.
The baseline photo and positive-only raw SAM mask are unchanged. The
expanded regression run recorded 126 passes and four inherited failures.

- [Mirror attribution](V13_3_13_FINAL_TRANSFORM_MIRROR_ROOT_CAUSE.md)
- [Translation attribution](V13_3_13_FINAL_TRANSFORM_TRANSLATION_ROOT_CAUSE.md)
- [Local segmentation ablation](V13_3_13_FINAL_TRANSFORM_LOCAL_ABLATION.md)
- [Independent object verification](V13_3_13_FINAL_TRANSFORM_LEGACY_VALIDATOR.md)
- [Halo attribution](V13_3_13_FINAL_TRANSFORM_HALO_ATTRIBUTION.md)
- [Regressions](https://github.com/rajan00767-wq/vsoul-studio/blob/56bf600b1a8b3a7bc38ef6ab36af5f8d199ace14/V13_3_13_FINAL_TRANSFORM_REGRESSION.md)
