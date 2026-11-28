# V13.3.13 ownership transitions on PA_04

Frozen A and D replay byte-for-byte against the archived photographs from
`dfafd2e9f2e40c61881f2c5c30644a9a22cf23db`. D hair and accessory masks
also match the archive. Evaluation uses the accepted PA_04 frame, excluding
ambiguous, contested and unlabelled pixels. The original masks are preserved.

| Exact A → D change | All pixels | Evaluated dress | Evaluated bow |
|---|---:|---:|---:|
| Hair only → accessory only | 4,971 | 770 | 3,736 |
| Hair only → explicit garment | 1,596 | 574 | 853 |
| Accessory only → explicit garment | 513 | 217 | 167 |
| Both → accessory only | 7,830 | 789 | 3,169 |
| Both → hair only | 5,592 | 67 | 159 |
| Evaluated genuine bow → explicit garment | 1,088 | 0 | 1,088 |
| A accessory claim on genuine bow → hair only | 159 | 0 | 159 |
| Archived accessory uncertainty → accepted | 0 | 0 | 0 |

The uncertainty figure uses the archived G/H accessory-refinement uncertainty
snapshot. Both archived accepted accessory masks match A exactly. A did not
publish a unified uncertainty mask across all source layers, so no joint
uncertainty history can be inferred from raw claim absence.

For evaluated dress, A's 239 accessory-only pixels include 22 that remain
accessory-only in D. The 770 hair-only and 789 overlapping transfers bring
D's accessory-only total to 1,581. The raw claim matrix has an explicit
`neither` state. It captures releases to no hair/accessory claim regardless
of whether the resolver declared garment. The separate garment masks identify
the explicit verdict.

**Both removal and migration occurred.** Across the 128,914-pixel evaluated
dress domain, 839 pixels lost majority joint alpha and none gained it in D.
Another 1,559 changed to accessory-only ownership from a hair-containing
claim. The migrations explain why improvement in hair precision can coexist
with visible original fabric.

The evidence archive includes eight transition masks and source overlays plus
`A_to_D_transition_codes.png`. Its code is four times the A raw claim index
plus the D index, in order neither, hair, accessory, both. Metrics JSON
contains complete matrices for the image, evaluated dress and evaluated bow.
