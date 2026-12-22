# V13.3.13 transformation robustness

The PA_04 final offline photograph and raw positive-only SAM mask are frozen. Both baseline replays reproduce the photograph pixel for pixel. The frozen evaluation records 98.64% bow precision, 98.84% recall, 97.51% IoU, 99.13% rendered bow coverage, 0.094% dress leakage, and 0.99339 facial similarity. Hair precision and recall remain 95.57% and 97.10%. The supported edge RGB unmixing, disputed braid wedge, unsupported boundary, and Porter-Duff coverage are unchanged.

Suite A transports the registered RGB and alpha plates. Suite B independently reruns source parsing, accessory localization and presence, positive-only SAM and registration, starting from the frozen generated garment input. Per-case reports contain images, layer and effective alphas, IoU, facial similarity, braid gate and hair-component counts, registration, sampling masks, histograms and measured stage timings. Red in the comparison overlay marks a missed reference accessory pixel. Cyan marks an extra selected pixel.

## Remaining quality gates

The historical halo gate fires when more than 500 transition pixels have all RGB channels above 230 for this reference. The frozen baseline has 694, with median RGB (241, 240, 237) and median effective alpha 253. All 694 exceed alpha 30, 239 overlap hair ownership, and 96 overlap garment alpha. The background cleanliness gate passes and there is no colored-spill failure recorded. The bright edge is present in the photo, and the aggregate gate does not distinguish a fringe from other bright foreground. The `white_transition_rgb_mask.png` and individual alpha plates show where the evidence lands. The threshold and gate were retained.

In the fresh baseline, the legacy validator finds 12 expected fragments and fails seven named tails. Together the seven masks cover 2,169 pixels and overlap the frozen accepted bow by one pixel. They are entirely inside the valid domain and each has median effective alpha 254. The largest failed tail expects 1,138 pixels, matches source RGB at 123 pixels under the legacy threshold, and overlaps the accepted bow at one pixel. The legacy mask expectations explain this contradiction in a pixel-identical baseline. RGB and alpha demonstrate that the reported missing pieces largely refer to other rendered foreground. This evidence does not qualify the transformed bow masks as complete. No object gate was changed.

Crop-shift corrects the geometry verdicts only. The experiments preserve photographic failures for review. No production configuration changed, no diffusion ran, and the six frozen production cases remain unrun.

## Ten-case results

| Suite | Transform | Bow pixels | Bow IoU | Face similarity | Original | Sampled | Remaining gates |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| A | Baseline | 14,810 | 1.0000 | 0.9934 | Fail | Fail | Halo |
| A | Mirror | 14,810 | 1.0000 | 0.9907 | Fail | Fail | Halo |
| A | Resize | 8,329 | 0.9998 | 0.9942 | Pass | Pass | None |
| A | Translation | 14,808 | 1.0000 | 0.9965 | Fail | Fail | Halo |
| A | Crop-shift | 14,810 | 1.0000 | 0.9972 | Fail | Fail | Halo |
| B | Baseline | 14,810 | 1.0000 | 0.9934 | Fail | Fail | Legacy bow, Halo |
| B | Mirror | 18,381 | 0.7938 | 0.9928 | Fail | Fail | Legacy bow, Halo |
| B | Resize | 8,441 | 0.9635 | 0.9938 | Fail | Fail | Legacy bow |
| B | Translation | 11,709 | 0.7584 | 0.9960 | Fail | Fail | Legacy bow, Halo, Bow area |
| B | Crop-shift | 15,933 | 0.9087 | 0.9975 | Fail | Fail | Legacy bow, Halo |

Suite A passes 1/5 and Suite B passes 0/5 under either geometry evaluation. The severed-braid check passes in all ten cases. Translation still loses 20.9% of the expected accessory area against a 20% limit. Mirror adds accessory pixels and reaches only .7938 IoU. The surviving mask changes are evidence of remaining segmentation and registration sensitivity.

The measured Suite B SAM stage is 72–235 ms across the five poses, including crop preparation, encoding, decoding and synchronization. Parser-through-registration and compositor timings are recorded separately in the metrics.

Verification ran 97 passing tests and reproduced one older matte failure at the frozen checkpoint. A separate regression selection also reproduced three older failures at that checkpoint, two checked-fabric assertions and a prompt-budget assertion. The new sampled-domain fixtures all pass. The archived frozen run retains its original 58-test result.
