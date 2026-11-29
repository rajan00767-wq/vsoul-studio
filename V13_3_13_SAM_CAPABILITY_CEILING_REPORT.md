# V13.3.13 SAM capability ceiling

A2 runs only after the automatic phase and uses a separate command and process. Each visible reviewed bow or braid tie supplies its own reference-derived box and interior clicks. The white ribbon gets up to two clicks on the tails. None of those inputs reaches A1, A3, the frozen pilot or a production path.

A2 uses SAM's highest model-confidence candidate for its main score. Micro raw precision was 98.84%, recall 90.09% and IoU 89.15%. Owned IoU was 88.16%. Four of 15 positive poses crossed 90% owned IoU. The best-of-three mask chosen retrospectively using reference IoU is logged separately per object. Its median across 30 oracle object/pose trials was 90.80%, with a 64.51–93.23% range. The latter is an evaluation-only upper bound.

| Source and pose | A0 B+C owned IoU | A1 owned IoU | A2 owned IoU | A3 owned IoU |
| --- | ---: | ---: | ---: | ---: |
| Clear double bow, baseline | 0.00% | 78.79% | 91.02% | 48.84% |
| Clear double bow, translation | 11.33% | 65.35% | 90.88% | 78.30% |
| White ribbon, baseline | 10.62% | 10.46% | 61.45% | 46.35% |
| White ribbon, translation | 0.00% | 41.28% | 62.01% | 0.00% |
| Pink bow, baseline | 73.52% | 71.23% | 77.16% | 67.92% |
| Pink bow, translation | 0.00% | 82.78% | 82.97% | 0.00% |

With oracle prompts, both upper bows and both lower ties are handled as four independent instances. On the double-bow baseline their owned recalls reach 92.0%, 90.3%, 95.3% and 91.0%. The automatic baseline has a single footprint that spans both upper bows and one lower tie. One-to-one object attribution can only assign its selected candidate once. The A1 right-bow and left-tie pixels have 90.9% and 94.0% union owned recall, but neither receives a distinct matched detection. The metrics give both one-to-one and union recall.

The white ribbon remains difficult with a complete box and points on the tails. At baseline and translation, A2 raw IoU is 67.28% in both poses and owned IoU is 61.45% and 62.01%. Owned tail recall spans 37.4–43.0% across the five poses. Thus better proposals and clicks can recover a large share of the result, but they leave a substantial thin-ribbon segmentation loss under this decoder. Ownership accounts for only part of it. Compare part-aware or thin-structure alternatives under separate approval. No new model or additional diffusion was used.
