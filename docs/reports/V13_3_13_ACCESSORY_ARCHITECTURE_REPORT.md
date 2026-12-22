# V13.3.13 accessory architecture reassessment

Production promotion remains rejected. The four development portraits and five poses give 20 cases per arm. The approved pilot, annotation masks and source evidence were reused without rerunning source models. The A0 control is the archived B+C arm. Archived P2 and normalized-local results are also carried into the metrics. A1 bypasses pre-SAM presence offline, A2 supplies independent reference prompts in a separate process, and A3 validates multiple automatic SAM candidates after decoding.

| Arm | Raw precision | Raw recall | Raw IoU | Owned precision | Owned recall | Owned IoU | Positive poses at ≥90% owned IoU | Verified negative poses with zero false pixels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 frozen B+C | 81.03% | 44.90% | 40.63% | 85.88% | 44.26% | 41.26% | 0/15 | 5/5 |
| A1 offline bypass | 73.17% | 83.19% | 63.74% | 75.54% | 82.05% | 64.82% | 0/15 | 0/5 |
| A2 oracle | 98.84% | 90.09% | 89.15% | 99.06% | 88.90% | 88.16% | 4/15 | N/A, zero automatic proposals tested |
| A3 segmentation first | 38.39% | 83.45% | 35.67% | 62.55% | 82.13% | 55.06% | 0/15 | 1/5 |

Per-pixel scores use only reviewed, sampled, unambiguous pixels. The negative false-pixel check uses the full sampled no-bow image. A1 selects a positive-only single SAM mask using the automatic footprint/seed points. If that footprint has no anatomy-safe point, it tries the already discovered seed alone with the anatomy exclusion intact. A1 shows that presence suppresses real recoverable accessory area, along with genuine negatives. It selects 2,584–4,892 false owned pixels on the five no-bow poses.

A3 runs the same automatic prompts with SAM multimask output, then checks full-object hair attachment, independent facial anatomy, source seed support, garment continuation, and RGB boundary strength. It abstains on weak separation and repeated textile. Existing threshold levels were reused for those cues. The negative still has up to 5,511 false owned pixels. A3's highest-scoring surviving candidate sometimes spans garment or combines objects. Ranking multiple outputs adds ambiguity when the input grouping and prompts mix object instances. This particular segmentation-first trial fails the negative safety requirement and remains offline. The frozen negative outcome stays 5/5.

For a separately approved round, compare fixed one-object proposal splitting and thin-structure segmentation on a disjoint validation set. Require instance-local clicks and an independent negative holdback before reintroducing a segmentation-first candidate. Keep surface continuity checks on the complete mask and distinguish hair attachment from simple proximity. The long-tail oracle performance warrants considering a model or architecture that explicitly supports fine elongated structures. No alternative model was added here.

## Runtime and memory

| Arm | SAM calls | Timed arm work, total | Median later case | Peak allocated / reserved |
| --- | ---: | ---: | ---: | ---: |
| A0 archived B+C | 38 | 28.03 s | 631 ms | 566 / 680 MiB |
| A1 | 82 | 5.54 s | 206 ms | 559 / 648 MiB |
| A2 | 30 | 2.72 s | 62 ms | 559 / 648 MiB |
| A3 | 82 | 10.97 s | 312 ms | 559 / 648 MiB |

A1 and A3 timed work uses the same proposal set and call count, including per-crop image encoding, candidate decoding, and source ownership. A3 includes post-mask validation. Shared automatic proposal replay is timed separately. A0 has a different archived stage boundary and is not a like-for-like speed comparison. Cold process model loads were 2.67 s for automatic and 2.71 s for oracle. First-case timed work measured 796 ms for A1 and 712 ms for A2. A3 took 1,214 ms on the same baseline after A1 had already warmed the shared model. Warm medians exclude the first case and include zero-call cases. There was no independent cold A3 process. GPU peaks are PyTorch allocations and reservations.

No registered garment plates were verified. Rendered quality, garment leakage and identity preservation were not scored. Matching-pattern generalization remains unverified. PA_04, the six frozen production cases, production defaults and the performance worktree remain untouched. The focused regression run passed 36 tests, including four deterministic geometry checks. This closes one diagnostic round.
