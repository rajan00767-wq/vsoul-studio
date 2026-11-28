# V13.3.13 P2 stabilization

P2's raw SAM mask is frozen byte for byte. Raw precision, recall and IoU
remain 98.64%, 98.84% and 97.51%. The correction runs entirely in the offline
ownership and alpha replay. Neither SAM nor Qwen is loaded for the replay.

| PA_04 metric | P2 | Anatomy only | Stabilized |
|---|---:|---:|---:|
| Majority rendered bow coverage | 99.13% | 99.13% | 99.13% |
| Measured dress source-majority pixels | 171 | 171 | 121 |
| Dress leakage over 128,914 evaluated pixels | 0.133% | 0.133% | 0.094% |
| Residual wedge source-majority pixels | 341 | 341 | 341 |
| Face similarity | .98882 | .99248 | .99247 |
| Hair precision / recall | 96.34% / 96.50% | 95.53% / 97.10% | 95.57% / 97.10% |

The localized dress correction revisits existing hair-only claims below the
source-derived facial envelope. It requires semantic cloth, continuation
into surrounding source garment and incompatibility with the appearance of
confirmed hair. Consensus hair and occupied ribbon are exempt. It removes
50 evaluated majority-source dress pixels, moving below the target.
It gains and loses zero majority-covered bow pixels. Eleven labelled bow
pixels change final RGB through nearby alpha changes, without crossing the
coverage threshold.

All 341 remaining wedge pixels are dominated by joint source alpha.
Of these, 322 have hair ownership and 19 accessory ownership, with zero
dominant visible-skin contribution. Both parsers label 316 as hair.
The conservative skin correction had no measured effect on the evaluated
wedge. These conflicting source observations and provisional skin labels
do not support deleting those pixels without braid damage. The masks and
RGB contributions are included for review.

Measured median anatomy and leakage preparation is recorded in metrics.json,
independently of the preserved 452 ms warm SAM stage from the frozen P2 run.
SAM was not timed again. No negative prompt or P4 boundary operation ran.
All 56 focused tests pass. The prominent regression is corrected, but the
unsupported contour pixels, wedge and hair accuracy gates remain open.
Production flags, legacy opt-in and focus cases are unchanged.
