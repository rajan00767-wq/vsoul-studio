# V13.3.13 rendered bow loss and recovery

Frozen D loses 1,123 of the 10,428 evaluated bow pixels that had majority
effective joint alpha in A. Zero previously submajority pixels cross into
majority coverage in D. The evaluated bow domain contains 14,427 pixels.

| Primary attribution | Lost pixels |
|---|---:|
| Explicit garment verdict | 1,070 |
| Joint ownership removed without explicit garment/skin verdict | 12 |
| Retained claim with positive, submajority feathered alpha | 41 |
| Skin verdict, head/neck exclusion, coverage, or other | 0 |
| **Total** | **1,123** |

The priority table counts each lost pixel once. The independent flags show
941 lost pixels had a hair claim removed and 220 had an accessory claim
removed, with overlap between those flags. Post-feathering rejection zeroed
759 positive values, crossing the majority threshold for 28 of them. Those
28 already had an explicit garment verdict. Forty-nine lost pixels had
positive final joint alpha below 128, including 41 whose primary cause is
feathering of a retained claim. The unchanged complementary coverage step
caused zero downward threshold crossings.

The original source and edge-treated source-layer RGB, A/D final RGB, binary
claims, preguard feathered alpha, postguard alpha and final effective weights
are exported alongside the masks. RGB images cropped at the source's native
scale and the compositor's native 800 × 1024 scale retain their own pixel grid.

| Follow-up arm versus D | A→D losses recovered | All evaluated bow gains | Evaluated bow losses |
|---|---:|---:|---:|
| Safeguards | 7 | 7 | 10 |
| Recovery | 313 | 553 | 0 |
| Combined | 318 | 558 | 9 |

The combined arm raises coverage from 64.50% to 68.30%. Some gains restore
areas already below majority in A. Actual photographs improve portions of
the printed fabric, but visible holes and detached fragments remain. The
combined result stays below A's 72.28% coverage. All arms use real source RGB
and existing cached registration; no generated or interpolated fabric is
introduced.
