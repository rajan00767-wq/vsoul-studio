# V13.3.13 thin ribbon model comparison

Each reviewed object receives the same native-coordinate crop, box and positives in all three segmenters. The white ribbon uses separate points on its visible tails. The scoring pass verifies that all 30 object prompt records match exactly across models. Each model uses its own released preprocessing and confidence ranking. Masks are lifted into the same source grid and clipped to the same valid domain. The evaluated HQ-SAM path uses its converted Transformers checkpoint and default mixed mask heads under BF16 autocast. Its result applies to that implementation and protocol.

| White-ribbon pose | Tiny raw IoU | Small raw IoU | HQ raw IoU | Tiny tail recall | Small tail recall | HQ tail recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 67.28% | 56.24% | 16.36% | 50.96% | 51.73% | 11.12% |
| Mirror | 64.51% | 56.56% | 8.57% | 49.28% | 52.85% | 9.13% |
| Resize | 66.99% | 56.49% | 17.11% | 50.56% | 50.99% | 8.51% |
| Translation | 67.28% | 56.24% | 16.36% | 50.96% | 51.73% | 11.12% |
| Crop-shift | 67.28% | 56.24% | 16.36% | 50.96% | 51.73% | 11.12% |

Small increases mean tail recall by 1.26 points and decreases white-ribbon IoU in each pose. The baseline Small mask retains 3,447 reviewed true pixels and labels 1,030 reviewed false pixels. Tiny retains 3,461 true pixels and labels 45 false pixels. The thin gains do not justify the broader white-ribbon errors.

On the blue baseline, the Tiny and Small raw IoU are 91.62% and 91.74%. Small's blue mirror IoU is about 91.7% versus Tiny's 89.4%. For the pink bow on crop-shift, Small achieves 81.9% versus Tiny's 61.3%, with higher agreement to its own transported baseline. Small shows application-specific stability gains, without solving the ribbon problem. HQ-SAM has a low white baseline result even if the best candidate is selected retrospectively against annotations. Its baseline best-of-options white IoU is about 26.7%. That does not rule out every HQ-SAM runtime or prompt mode.

All overlays depict raw masks. Green shows reviewed true pixels, orange shows missed reviewed pixels, and blue shows false pixels in the reviewed domain. The results score boundary behaviour at the source pixel level via the annotated masks and separate tail coverage. A separate two-pixel boundary check found 394 reference contour pixels with fully reviewed neighbourhoods. Boundary F1 was 6.32% for Tiny, 6.15% for Small and 1.21% for HQ-SAM. Boundaries beside unlabelled pixels are excluded. These restricted scores do not characterize all visible accessory edges. No ownership or rendered conclusions apply.
