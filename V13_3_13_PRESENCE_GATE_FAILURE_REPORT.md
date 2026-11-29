# V13.3.13 presence gate failure

The clear double-bow baseline has 93.59% proposal recall with corroborated B+C. All five decisions and reasons were reproduced exactly from the pinned cache. No region passed, so all prepared clicks were discarded before SAM and ownership received an empty mask.

| Region | Pre-SAM decision | Safe seed/footprint pixels | Potential clicks | Attachment rim | Boundary strength | Garment ring | Role |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Abstain, weak hair attachment | 73,888 | 5 | 0.000 | .954 | .633 | Full-image crop. Covers 94.1% of left bow, 91.6% of right bow and 97.5% of left tie. |
| 1 | Abstain, weak hair attachment | 25,984 | 5 | 0.000 | .812 | .762 | Covers 94.2% of right tie. |
| 2 | Abstain, weak hair attachment | 24,282 | 5 | 0.000 | .752 | .628 | Lower region with no reviewed accessory pixels. |
| 3 | Reject, garment continuation and weak boundary | 872 | 5 | .009 | .384 | .555 | No reviewed accessory pixels. |
| 4 | Reject, garment consensus with no exposed silhouette | 140 | 5 | .297 | .013 | .648 | No reviewed accessory pixels. |

All three abstentions have grouped seed continuity 1.00. Their common failure is attachment below the .03 cutoff. Region 0 spans whole bows, braid interfaces and non-objects. Its large footprint makes narrow hair contact poorly represented by the consensus-hair rim fraction. The pre-SAM boundary guard is rejecting a mixed discovery region, several of whose constituent objects SAM can segment. A1 detects 21 scorable clicks on this case, only eight of them on a true accessory. Bypassing the gate exposes both the recall loss and the importance of preserving a negative check.

## Translation and scale

Each of the 20 cached RGB arrays and valid-domain masks exactly matched a fresh deterministic transport of its pinned source. Source-to-local click mappings round-tripped in decoded regions. No full-frame landmark canonicalization ran. Face and head-neck comparisons measure transformed parser/extractor evidence against the transported baseline, rather than a new landmark alignment step.

| Translated input | Face-mask overlap vs transported baseline | Legacy accessory evidence IoU | H accessory evidence IoU | B+C proposal recall | B+C owned IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Double bow | .988 | .945 | .770 | 93.56% | 11.33% |
| White ribbon | .957 | .453 | .683 | 60.44% | 0.00% |
| Pink bow | .000 | .739 | .698 | 91.60% | 0.00% |

Face-mask centroids differ by roughly (+1.0, +1.4) px for blue and (-0.9, -0.5) px for white after accounting for the intended shift. Pink source identity extraction was already flagged in all five pilot poses. Its translated face mask has zero overlap, and its head-neck IoU is .290. These are source evidence instabilities, separate from the verified coordinate transforms.

Native image sizes affect integer morphology. Discovery scales grouping dilation and search radius with the rounded minimum image dimension. In the 335-pixel pink image and its 251-pixel resize, the integer scale remains 3. Presence additionally uses fixed 2-, 3- and 4-pixel rim, prompt-exclusion and skin-neighborhood radii. Exact coordinate round-trip tests pass. These threshold choices do not establish scale invariance.

Proposal coverage, whole-object grouping, and point accuracy need separate tests. On white translation, only two of 12 scorable A1 clicks land on an accessory and 16 are in unreviewed areas. Pink translation has 91.60% proposal recall and zero B+C calls, while bypass recovers 82.78% owned IoU and A3 falls back to zero. On blue translation, A1 and A3 recover 65.35% and 78.30% owned IoU, but one-to-one assignment still misses the right bow and lower right tie. The full JSON records global and crop coordinates, per-object footprint recall, exact feature values and reasons, and per-candidate A3 decisions.
