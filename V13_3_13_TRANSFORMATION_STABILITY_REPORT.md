# V13.3.13 transformation stability

The 20 cached RGB and valid-domain planes were verified against the pinned original sources. Proposals and clicks use source pixels with crop offsets checked at decode time. There is no full-frame orientation or landmark normalization. Component separation and local context follow the observed component's area and dimensions. Thick-interior thresholds are bounded, and contact uses direct one-pixel adjacency on the sampled grid. Narrow reconstruction uses object-scaled bounded travel and integer direction samples. Rounding and fixed neighbourhood caps remain explicit limitations. Verified coordinate round-trip does not establish scale invariance.

| Positive source | B4 baseline owned IoU | Mirror | Resize | Translation | Crop-shift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clear double bow | 77.94% | 77.6% | 78.4% | 78.24% | 77.9% |
| White ribbon | 0.30% | 5.4% | 2.0% | 18.34% | 7.0% |
| Supplemental pink bow | 71.73% | 70.7% | 74.3% | 0.00% | 0.00% |

The blue B4 mask overlaps its transported baseline prediction at 93.36–95.78% IoU in transformed cases. Stable outputs still miss an object and the reference gate. The white mirror and translation align to the noisy baseline prediction at only 11.54% and 14.36% IoU. The white translation improves on B0's zero, while validation still discards important parts in other poses. The pink translation gets 62.29% B2 owned IoU and loses all ten candidates to B3's object-contact check. Its source identity extraction was already flagged in the frozen pilot. Geometry parity cannot resolve changes in source semantic support.

The regression run passed 44 focused tests. They include source/crop coordinate round-trip, valid-padding exclusion, resize rounding, component bridge separation and retained thin branches, and constrained-growth positives and negatives. The authoritative JSON keeps all pose and object metrics, prompts, recovery cost and source-mask consistency to the baseline. This is development evidence. Matching-pattern generalization, identity and rendered quality remain unverified.
