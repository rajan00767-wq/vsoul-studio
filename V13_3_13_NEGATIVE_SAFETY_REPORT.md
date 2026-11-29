# V13.3.13 negative safety

The verified no-bow portrait remains the real negative. Its sampled-frame false owned accessory pixels are:

| Arm | Baseline | Mirror | Resize | Translation | Crop-shift | Zero-false poses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 frozen A0 | 0 | 0 | 0 | 0 | 0 | 5/5 |
| B1 | 3,220 | 4,209 | 2,381 | 4,227 | 3,563 | 0/5 |
| B2 | 3,620 | 3,063 | 2,345 | 3,118 | 3,638 | 0/5 |
| B3 | 0 | 0 | 34 | 0 | 80 | 3/5 |
| B4 | 0 | 0 | 42 | 0 | 85 | 3/5 |

B3 removes the larger attachments that passed the previous A3 diagnostic, but still admits one hairline candidate on each failed pose. The resized candidate has 11 edge pixels touching independently supported hair and 17.8% facial-anatomy overlap. The crop-shift candidate has 16 contact pixels and 18.0% facial overlap. Both overlap proportions are below the inherited .20 rejection condition. Even observed hair contact plus source agreement is insufficient at these edges. B4 adds eight and five false owned pixels, respectively. Neither new post-validation arm satisfies the zero-pixel requirement. The frozen B0 negative outcome remains intact.

Eleven pre-existing synthetic negatives were kept separate from this real pilot and the narrow-branch unit tests. They include checked, striped and floral garments, collar contact and hair-like dark cloth. They all produce zero final pixels, but also zero instance/SAM calls, so that fixture holdback exercises proposal rejection only. The five separate unit barrier tests exercise constrained growth with provided source semantics. No disjoint authorized real portrait set was available in this round. Do not infer real negative generalization from these synthetic fixtures.
