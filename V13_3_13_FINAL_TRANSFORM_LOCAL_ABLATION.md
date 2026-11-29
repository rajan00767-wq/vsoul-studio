# V13.3.13 bounded local segmentation ablation

The frozen corroborated presence check admits the same crops as the reviewed run. The baseline and all five Suite A cases keep their prior masks and coverage solver. Four extra experimental decodes per admitted transformed Suite B region are measured individually. No model weights, SAM settings, scene registration, diffusion or ownership equations change.

Round one isolates crop context and prompt placement and then tests source-supported proposal expansion. The context-only arm changes the image crop while keeping the original prompt box and positive coordinates in source space. The prompts-only arm uses seed-interior distance peaks with scale-relative spacing. The expanded arm adds the anchored source footprint and agreed nearby source evidence, then uses the expanded box, context and stable positives.

Round two tests a scale-normalized local crop with reversible left-side reflection determined by the observed face and accessory position. Positive points and the box undergo the same pixel-center resize and reflection as the crop. The mask maps back to the same sampled source coordinates. Rectangular context is clipped to valid samples. There is no full-frame canonicalization. An unreflected crop at the reference sampling scale also serves as a direct replay control.

The analysis uses the transported accepted bow and independent annotations after inference. No reference mask enters presence, crop generation or SAM. The outcome includes reviewed control photos for all ten cases and additional complete photographs for every arm.

| Automatic transform | Reviewed | Context only | Prompts only | Expanded | Normalized local |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 100.00% | Frozen | Frozen | Frozen | Frozen |
| Mirror | 79.38% | 79.38% | 90.81% | 90.32% | 95.92% |
| Resize | 96.35% | 96.35% | 95.90% | 95.94% | 96.12% |
| Translation | 75.84% | 75.84% | 0.13% | 0.12% | 0.12% |
| Crop-shift | 90.87% | 93.69% | 96.54% | 96.11% | 96.11% |

The first context rule returned the original crop on mirror and translation. A separately timed wider-context control completed that same ablation with a 40-pixel margin and fixed in-frame prompts. It changes mirror raw IoU from 78.74% to 84.78% and translation raw IoU from 75.48% to 73.03%. The two extra decodes took 560 ms (first execution) and 111 ms. The regular four arms took 61–76 ms per inference across the four transformed scenes. Each alternative downstream replay was timed separately in the JSON.

The normalized arm substantially improves the mirrored photograph, but the same prompt strategy is unstable on translation. No tested recipe meets 90% for all automatic poses. The evidence set therefore keeps all ten reviewed replay photos and presents the 16 complete alternative photographs alongside them. There is no per-pose change selected using annotation scores. The two legacy geometry failures at the bottom of crop-shift still clear with the sampled domain. The overall historical and sampled suite result remains 1/10.

For review, a broader bounded validation should first lock a source-local proposal and prompt rule on separately labeled portraits that includes genuine narrow tails, bows and clothing with matching prints, and verified no-bow cases. Evaluate one held-out set across the same four transforms and compare proposal recall, prompt-in-component rate, and raw/owned/photometric retention per part. Require at least 90% automatic reference IoU per transform and verify paired garment-contamination counts before considering the six frozen cases. A rule that cannot retain the narrow-tail cohort should stop at proposal design.
