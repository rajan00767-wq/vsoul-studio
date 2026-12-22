# V13.3.13 limited presence generalization

The controlled comparisons reuse the frozen positive-only SAM strategy,
the Tiny checkpoint and cached source semantics. The real-smoke P2 masks
reproduce byte for byte. The 27 synthetic fixtures retain their existing
semantic stand-ins and truth; fixture truth is used only for scoring.

A tests an observed connected hair path from a reliable anchor to an
object contour, allowing one-parser hair along that path instead of
requiring only local dual-parser rim contact. B keeps separate
seed-supported RGB components in a single proposal instead of limiting
seed continuity to the largest component. C verifies repeated textile
structure on an entirely semantic-cloth seed against the wider observed
garment. Each mechanism is evaluated independently. Already accepted P2
positives are preserved, apart from explicit rejection in the C arm.

| Measure | P2 | A pathway | B grouping | C textile |
|---|---:|---:|---:|---:|
| Positive synthetic empty masks (16 total) | 6 | 6 | 5 | 6 |
| Checked negative forbidden pixels | 575 | 575 | 575 | 0 |
| Checked bow recall | 100% | 100% | 100% | 100% |
| PA_13 visible bows kept, visual only | 2 | 2 | 2 | 2 |
| PA_13 extra accepted region | 0 | 1 | 0 | 0 |
| PA_16 accepted mask pixels | 0 | 0 | 0 | 0 |

A's recovered path admits PA_13 region 7 near the braid/garment end,
adding 680 pixels that are outside the reviewed bow regions. It fails to
recover the weak synthetic positives. An observed hair-like path is
insufficient proof of attachment to an accessory.

B recovers the split multiple-accessory stress fixture with 4,427 of
4,428 evaluation pixels and zero false positives. Minimal hair overlap,
garment-surrounded accessory, long-braid accessory, the thin-braid case,
and simulated lighting still produce empty masks. Those are abstentions
on positive fixtures and remain missed detections.

C removes the tested checked-garment leak and preserves the genuine
checked-bow fixture. It leaves PA_13 and PA_16 identical to frozen P2.
This is useful isolated evidence, with no new production gate enabled.
No combined arm or further threshold search was attempted.

Per-case region decisions, candidate masks, segmentation stage timings and
visual overlays are included. PA_13 and PA_16 are smoke tests without
dense labels. Neither their results nor the synthetic fixture outcomes
establish wider real-photo reliability.
