# V13.3.13 accessory presence validation

P0 preserves the archived S2 masks. P1 admits a region before decoding only
when the presence gate accepts it. P2 additionally chooses positive points
inside the seed and locally separated source object, away from skin. P3 adds
individual negative points corroborated by anatomy or background outside the
positive envelope. P4 was left unrun because the fixture gate and P3 regressions
do not support another boundary pass. All arms reuse official SAM 2.1 Tiny,
the same frozen inputs, and unchanged blending. PA_04 labels are used only
after decoding and selection.

The gate measures independent spatial evidence. A seeded local image
segmentation supplies a footprint. Its external compactness, contrast across
the contour relative to interior texture, and seed support are measured along
with hair contact, face/skin exclusion, foreground silhouette, textile
continuity and a repeat test against adjacent garment. Hair contact remains
an attachment cue. Proposal agreement supplies candidate seeds, but earns no
independent presence vote. Legacy, H and Recovery reuse the same RGB and
semantic priors, so the same errors can survive across all three. A crop can
be rejected for a positive competing explanation or withheld as uncertain.

| Source | P0 visible accessories / false regions | Accepted / rejected / abstained | Visible accessories detected after gating |
|---|---:|---:|---:|
| PA_04 | 1 / 5 | 1 / 3 / 2 | 1 |
| PA_13 | 2 / 6 | 2 / 3 / 3 | 2 |
| PA_16 | 0 / 7 | 0 / 4 / 3 | 0 |

These are visual region counts for PA_13/16, with zero visually missed bows
on PA_13 and no accepted masks on PA_16. PA_13 retains minor edge spill in
accepted regions. Three PA_16 proposals remain unresolved abstentions and
are separate from the four rejected false regions. No dense pixel labels
were assigned to PA_13/16.

- PA_04 region 5 contains the floral bow, 0 and 4 are withheld for weak
  boundary or attachment, and 1–3 conflict with face/skin anatomy.
- PA_13 regions 3 and 4 cover the visible left and right bows. Regions 1 and
  2 conflict with face/skin, 5 continues into the checked shoulder, and 0,
  6 and 7 have weak separability or attachment.
- PA_16 regions 0, 2 and 3 are weak hairline/temple regions. Regions 1, 4 and
  5 conflict with face/skin, and 6 follows the original collar fabric.

Every region has source, semantic arrays, legacy and reliable seed support,
prompt positions, crop and box geometry, candidate masks and score details,
individual judgment reasons, and overlays. Prior proposal agreement is
especially misleading around the PA_13/16 face, where simultaneous
near-hair texture and anatomy mistakes seed false crops. PA_13 corrected legacy
output is recorded separately. The controlled comparison retains the
original smoke priors so the effect of presence gating can be isolated.

## PA_04 discovery and cached photographic replay

| Measure | P0 | P1 | P2 | P3 |
|---|---:|---:|---:|---:|
| Raw bow precision | 62.62% | 97.28% | 98.64% | 97.44% |
| Raw bow recall | 86.89% | 86.89% | 98.84% | 65.85% |
| Raw bow IoU | 57.21% | 84.83% | 97.51% | 64.73% |
| New genuine bow pixels vs P0 | 0 | 0 | 1,727 | 347 |
| Raw dress contamination | 175 | 175 | 35 | 1 |
| Raw skin / hair contamination | 3,221 / 4,088 | 74 / 101 | 132 / 30 | 249 / 0 |
| Rendered bow coverage | 89.33% | 89.33% | 99.13% | 68.83% |
| Rendered majority source dress | 317 | 317 | 171 | 147 |
| Residual wedge skin | 331 | 331 | 341 | 328 |
| Face similarity | .99470 | .98836 | .98882 | .98890 |

P2 visibly recovers fabric inside both loops and across the tails, and 13,835
evaluated bow pixels have majority alpha and source-matching RGB. Small
edge specks and chest/neck issues remain visible. Dress leakage improves
from 0.246% to 0.133%, above the 0.1% target. The wedge increases from 331 to
341, and hair precision/recall remain below target at 96.34% / 96.50%.
Largest connected upper/lower braid coverage is 95.35% / 96.41%. P3 reduces
contamination but removes substantial genuine ribbon. The original P0
photograph and human-assisted R4 appear in the comparison for context.

## Robustness and timing

All 27 synthetic fixtures were retained. P2 left 575 forbidden pixels on the
checked-garment negative versus 581 for P0. On 16 positive fixtures, six
produced empty outputs after abstention: minimal hair overlap, long braid
accessory, garment-surrounded accessory, the two-subject multiple accessory
stress, thin braid, and strong lighting/shadow. Median positive IoU is .999
for P0, .989 for P1, .986 for P2 and .864 for P3. These fixtures supply
synthetic semantic masks and cannot establish real portrait robustness.

Median warm PA_04 presence processing took 314 ms separately. Localization,
presence, encoding and decoding totalled 452 ms for P2. PA_13 and PA_16
P2 warm stage sums were 609 and 319 ms respectively. The 319 ms run skipped
SAM for all seven withheld regions. One image embedding per admitted region
is reused across controlled decodes. Separate ablation decodes are excluded
from the warm stage sums. P2 ownership and alpha preparation took 5.4 ms.
CUDA peak allocation was 559 MiB and reservation 648 MiB. The process peak
working set was 2.31 GiB. No Qwen model loaded during segmentation.

**Decision.** This is a meaningful PA_04 and real-smoke improvement, with
material fixture failures and unresolved photographic defects. Stop at
independent review. No presence gate, legacy fix, or SAM arm was enabled
by default.
