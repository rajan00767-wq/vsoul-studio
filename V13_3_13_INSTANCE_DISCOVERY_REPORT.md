# V13.3.13 instance discovery

Completed one offline development round on the four cached pilot portraits and five poses. B0 reuses the frozen A0 corroborated B+C scores. B1 divides automatic source-supported pixels into connected components without bridging unsupported space. Thick component interiors initiate geodesic fronts inside each component. Equal-arrival seams remain unassigned. The original support within each front is retained, including thin branches. Each resulting instance has its own bounding box and local context. B2 changes only positive point placement, choosing the widest supported point in each of three bands along the instance's principal axis. B3 reuses each B2 decode and validates the segmented object. B4 reuses B3 and adds bounded thin recovery.

| Arm | Raw precision | Raw recall | Raw IoU | Owned precision | Owned recall | Owned IoU | Positive poses at ≥90% owned IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 frozen A0 | 81.03% | 44.90% | 40.63% | 85.88% | 44.26% | 41.26% | 0/15 |
| B1 split proposals | 71.27% | 85.10% | 63.36% | 72.31% | 84.49% | 63.84% | 0/15 |
| B2 instance-local prompts | 73.11% | 84.16% | 64.26% | 74.33% | 83.57% | 64.85% | 0/15 |
| B3 post-mask validation | 97.65% | 73.56% | 72.29% | 97.96% | 73.00% | 71.91% | 0/15 |
| B4 bounded thin recovery | 97.51% | 73.93% | 72.55% | 97.81% | 73.36% | 72.17% | 0/15 |

The blue baseline retains 92.83% proposal recall compared with B0's 93.59%. At least one separate proposal covers 25% or more of each of the four annotated objects while covering less than 25% of every other object. There are no proposals that cross that criterion on multiple objects. Its 41 proposals led to four distinct one-to-one matches in B1 and B2. B4 retains three of those matches and produces 77.94% owned IoU overall, losing the right lower braid tie. Across the 30 object/pose opportunities, 25 have a separate proposal. B1 and B2 get 30 one-to-one matches and B3/B4 get 23. A match here requires overlap, so these counts are distinct from full recovery or a passing IoU. The JSON includes unmatched output regions and both union and matched object recall.

The B2 sampling strategy reduces scorable point count from 879 to 534. Its precision changes from 238/879 (27.08%) to 142/534 (26.59%). It modestly improves mask IoU without demonstrating more reliable points. Unlabelled points are reported separately. B3 filters mismatched or weak masks using same-pixel source agreement, actual adjacent consensus-hair contact on the object boundary supported near its seed, garment overlap, repeated texture and independently protected facial anatomy. It abstains if none of the independent anatomy signals is available. Where a primary face mask is unreliable, head/neck and parser-consensus facial labels serve as protection. It still mistakes some hairline fragments on the negative. There was no global threshold relaxation.

## Runtime and GPU

| Arm | Warm median | Warm cases under 1 s | Longest case | Effective SAM calls |
| --- | ---: | ---: | ---: | ---: |
| B1 | 1.093 s | 9/19 | 3.896 s | 376 |
| B2 | 1.074 s | 9/19 | 3.549 s | 376 |
| B3 | 1.105 s | 9/19 | 4.264 s | 376 |
| B4 | 1.110 s | 9/19 | 4.460 s | 376 |

Times include source cues, discovery, automatic prompt selection, decoding and source ownership. Warm prior recovery was measured separately on the same cache and added to each case. Medians omit the first case. Archive B0 has a different timing boundary. Discovery alone had a 99 ms median. B3/B4 reuse B2 outputs, so the four arms jointly invoke SAM 752 times, with 376 calls also representing the effective decode cost if each downstream arm ran alone. The shared experimental GPU peak was 559 MiB allocated and 646 MiB reserved. Cold model loading was 2.37 s. Those peaks are PyTorch peaks for the shared run and are not independently attributable by arm.

The 95% precision, 95% recall, 90% IoU, zero false-pixel and subsecond targets were not all met. Production promotion stays rejected. No registered garment plates were verified, and rendered quality and identity are unsupported. Matching-pattern generalization stays unverified. No PA_04 tuning, additional model or diffusion occurred.
