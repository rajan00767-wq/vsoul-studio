# V13.3.13 localized automatic accessory extraction benchmark

The offline benchmark uses PA_04's frozen candidate, source semantics and
registration. S0 is the existing Recovery accessory output. S1–S4 are raw
benchmark discovery masks before any ownership handling. RGB support and mask
geometry were selected without the evaluation annotations.

| Arm | Precision | Recall | IoU | Loops | Knot | Tails | New bow pixels | New dress pixels | Skin pixels | Hair pixels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 Recovery | 67.80% | 58.35% | 45.69% | 49.28% | 97.89% | 61.87% | 0 | 0 | 1,169 | 1,185 |
| S1 GrabCut | 61.43% | 95.05% | 59.52% | 95.90% | 99.17% | 93.34% | 5,295 | 3,609 | 1,989 | 1,369 |
| S2 SAM positives + box | 62.62% | 86.89% | 57.21% | 86.56% | 97.15% | 85.47% | 4,917 | 32 | 3,221 | 4,088 |
| S3 SAM positives + negatives | 14.57% | 8.03% | 5.46% | 10.80% | 9.83% | 4.53% | 195 | 0 | 3,049 | 3,745 |
| S4 SAM multi-mask + selection | 45.15% | 98.59% | 44.86% | 98.27% | 98.44% | 99.00% | 5,906 | 961 | 6,307 | 9,463 |

New pixels are relative to S0 inside explicitly evaluated label domains.
S4's apparent coverage came with substantial anatomy contamination. S3's
negative points challenged the candidate but often selected the wrong object.

S1 and S2 met the offline replay gate of better IoU with no lower recall
than S0. Their unchanged-alpha replays admit each candidate through the
existing matte, anatomy and skin exclusions. Alpha preparation and blending
are unchanged. Acceptance is evaluated separately from the replay gate.

| Rendered measure | R1 Recovery | S1 GrabCut | S2 SAM | R4 diagnostic only |
|---|---:|---:|---:|---:|
| Bow coverage | 68.33% | 96.13% | 89.33% | 100% |
| Majority bow pixels matching source RGB | 9,158 | 13,677 | 10,423 | 14,104 |
| Original dress leakage | 1.38% | 4.06% | 0.246% | 0% |
| Wedge source-majority skin | 449 | 475 | 331 | 0 |
| Hair precision / recall | 95.20% / 96.51% | 96.54% / 96.36% | 96.31% / 96.47% | diagnostic |
| Largest connected upper / lower braid | 95.79% / 98.43% | 95.77% / 98.46% | 95.31% / 96.57% | 96.10% / 100% |
| Facial embedding cosine | 0.99389 | 0.99568 | 0.99470 | protected face unchanged |

S1 fills much of the bow but increases original dress and leaves a detached
floral fragment. S2 removes much of that leakage and reduces the wedge count,
but retains visible artificial holes and small lower-braid fragments.
Both protect facial identity. Neither meets the bow, hair and leakage
targets or clears the photographic defects.

## Generalization

The 27 synthetic fixtures include 16 positives and 11 negatives, with patterned
bow and garment contact, plain and split ribbons, thin braid, light and dark
hair, repeated accessory regions, and simulated hard lighting and shadow.
Each arm produced a nonempty output on one negative, the checked-garment
fixture. On that case S0/S1/S2/S3/S4 had 870/1,025/581/515/579 forbidden
pixels. Median positive IoU was .998/1.000/.999/.988/.994 respectively.
These use synthetic semantic inputs and are separate from real-photo results.

The PA_13 bows and PA_16 portrait with no visible bow were used for visual-only
source segmentation smoke tests. These cases are outside the six frozen cases.
PA_13 localized both bows but also seeded facial and garment regions. The
legacy extractor hit an array-valued predicate on PA_13; the benchmark
recorded that failure and used the existing discovery and refinement outputs
as the smoke-only prior. PA_16 produced seven unreliable regions even though
no bow was visible; SAM masks ranged from 29,594 to 44,542 pixels. No dense
truth or production uniform run was used for these two portraits.

**Benchmark decision.** SAM 2.1 Tiny fits the hardware and timing budget, but
the tested automatic prompts do not reliably distinguish accessories from
hair, dress and skin. The negative real portrait also fails. Stop with this
benchmark and keep all production flags and dependencies as they were.
No additional model or parameter search was performed.
