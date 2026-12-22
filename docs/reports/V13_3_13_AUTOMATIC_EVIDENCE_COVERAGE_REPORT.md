# V13.3.13 automatic evidence coverage on PA_04

The denominator is 14,427 explicitly evaluated bow pixels in the accepted
800 × 1024 processing frame. Ambiguous, contested and unlabelled pixels
are excluded. The audit replays the frozen Recovery path and inspects the
actual graph and resolver arrays. It runs no model or segmentation inference.

| Automatic signal | Evaluated bow pixels covered |
|---|---:|
| Raw SCHP hair / garment / skin | 165 / 14,101 / 0 |
| Raw BiSeNet hair / garment / skin | 4,942 / 9,320 / 0 |
| Accessory semantic labels from either parser | 0 |
| BiRefNet foreground matte at majority alpha | 14,427 |
| Legacy accessory proposal | 9,673 |
| H accessory proposal | 3,571 |
| Recovery graph support | 7,967 |
| Recovery accepted pixels outside H accessory | 4,738 |
| Firm garment verdict | 398 |
| Dual-parser hair consensus core | 147 |
| Recovery final skin rejection | 0 |

The matte is a foreground eligibility gate. Combining it with accessory
proposals would trivially cover the labelled bow while adding no bow ownership
evidence. Likewise, the garment label on most of the bow describes a semantic
conflict and supplies no positive accessory boundary.

| Union | Covered | Absent | Recall ceiling |
|---|---:|---:|---:|
| Legacy accessory, H accessory and Recovery graph | 10,663 | 3,764 | 73.91% |
| Above plus existing hair claims and raw hair/accessory semantics | 10,684 | 3,743 | 74.06% |
| Above plus earlier archived candidate support | 10,794 | 3,633 | 74.82% |

The last union is a generous sensitivity bound. Its historical support comes
from an earlier diagnostic in the same processing frame. It is separate
from the Recovery runtime evidence. Under that generous union, 2,141 of
7,151 loop pixels and 1,492 of 6,187 tail pixels are absent. All 1,089
evaluated knot pixels have support. Raw class labels, source matte, per-signal
masks and missing-evidence overlays are in the archive.

## Mutually exclusive primary attribution for R1

| Primary stage | Evaluated bow pixels |
|---|---:|
| Missing proposal in the broad current union, no final ownership and submajority joint alpha | 3,742 |
| Current evidence available, no final ownership and submajority joint alpha | 800 |
| Joint ownership present but effective alpha insufficient, or majority alpha with expected partial blend RGB | 727 |
| Correct effective alpha, attributable final RGB error when using the edge-treated source plate | 0 |
| Majority joint alpha and source-matching rendered RGB | 9,158 |
| **Total** | **14,427** |

The separate majority-only view has the same first two buckets, 27 owned
pixels below majority, and 9,858 majority pixels. One bow pixel absent from
the broad current union reaches majority through neighbouring feathered
coverage, which explains the 3,743 versus 3,742 counts. The 27 owned losses
are already present in precoverage alpha. None cross down through the existing
coverage adjustment, fall under the matte's identity-gate threshold, or sit
inside the protected head/neck exclusion. Of the 9,858 majority pixels,
700 differ from the source by more than eight channel values. Replacing
the edge-treated source with the original photograph and replaying the
same Porter-Duff weights fixes zero. The byte-exact final-RGB replay also
matches every arm. This isolates those 700 to expected partial mixing,
rather than a separate unexplained RGB error.

The archive includes per-pixel masks for each exclusive bucket and exact
source, registered garment, final RGB and precoverage/effective alpha arrays.
The floating-point weights expose source joint, source skin, garment and
background contributions and sum to one on each pixel. Accuracy metrics for
automatic arms are separate from the annotation-assisted outcomes.
