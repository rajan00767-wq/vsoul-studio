# V13.3.13 SAM negative prompt failure

The exact archived S2 positive-only mask and S3 joint-negative mask replayed
byte for byte on PA_04. Each archived negative category was reconstructed
in its original order. The audit reuses the crop embedding while decoding
frozen positives plus one category, then frozen positives plus one point at
a time. Evaluation uses the existing accepted label domain.

| Negative set | PA_04 raw bow recall | Prompt points tested individually | Inside an evaluated bow pixel |
|---|---:|---:|---:|
| None, frozen S2 | 86.89% | — | — |
| Hair only | 57.97% | 12 | 0 |
| Skin only | 80.73% | 12 | 0 |
| Garment only | 47.06% | 2 | 0 |
| Background only | 71.77% | 10 | 0 |
| All frozen negatives | 8.03% | 36 total | 0 |

The largest single-point losses all occur in the actual bow crop, region 5.
XY values are processing-frame coordinates.

| Point category and XY | Change in evaluated bow pixels |
|---|---:|
| Garment (478, 969) | −2,326 |
| Garment (503, 945) | −2,070 |
| Hair (570, 737) | −1,671 |
| Skin (453, 687) | −1,393 |
| Background (691, 640) | −969 |

No tested negative falls in an evaluated ribbon pixel. The background
point cited in the table is outside the scoreable domain. The
experiment therefore finds no direct evidence of a negative placed inside
accepted ribbon. This does not resolve excluded edges. The same embeddings
and positive points produce radically different shape hypotheses when a
negative is added, including hair-dominant or fragmented masks. The decoder
is sensitive to cross-object prompt combinations even when a point lies
outside the labelled ribbon.

P3 avoids the risky unseeded garment negatives and limits negatives to
corroborated anatomy/background beyond both the proposal and image-derived
object envelopes. Six negatives pass that rule in the PA_04 bow region.
It still lowers recall from P2's 98.84% to 65.85%, with visible damage.
P2's validated positives are the better photographic outcome. The audit
exports all candidate arrays, individual point effects, and cyan-point/red-loss
overlays. It supplies no reason to add a boundary pass or more negative prompts
before the presence limitations receive review.
