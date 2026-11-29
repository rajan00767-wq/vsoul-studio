# V13.3.13 thin-structure recovery

B4 starts only from a B3-accepted mask. It estimates the mask's LAB centre and applies an adaptive compatibility bound. A candidate pixel must lie between opposed source colour edges sampled in at least one local orientation. Traversal is limited to a foreground-valid corridor that excludes consensus hair, consensus garment and protected facial anatomy. Bounded geodesic growth can reach only corridors connected to the original mask. There is no unrestricted mask dilation or colour-only growth. This experiment tests narrow connectivity without forcing an explicit skeleton onto noisy ribbon boundaries.

| White-ribbon pose | B2 owned tail recall | B3 owned tail recall | B4 owned tail recall | B4 newly covered reviewed raw tail pixels |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 23.22% | 0.00% | 0.00% | 0 |
| Mirror | 10.74% | 9.93% | 10.14% | 6 |
| Resize | 5.03% | 3.17% | 3.48% | 5 |
| Translation | 35.08% | 34.94% | 35.50% | 16 |
| Crop-shift | 1.43% | 0.00% | 0.00% | 0 |

The add-on grows 3,700 raw pixels across the pilot, including 27 reviewed white tail pixels and 48 reviewed garment pixels. The garment counts use annotations only after inference. Consensus garment vetoes do not protect every human-annotated garment pixel. The fallback cannot recover disconnected tails or tails whose parent candidate was rejected. The earlier oracle had 37.4–43.0% white tail recall, so a residual thin-structure limit persists even with independently drawn prompts.

Controlled branch fixtures block labeled hair strands, clothing seams, checked regions, skin boundaries and a background object. A disconnected colour lookalike and a seed in a uniform field do not grow. These checks validate the barriers under correct source evidence. They do not establish generalization to unreliable semantic masks.

Few verified tail pixels were added and the negative errors worsened. Stop heuristic development after this round. For separate approval, benchmark a lightweight, high-resolution segmentation model or decoder designed for thin elongated structures. Compare it first on fixed reviewed per-instance crops, with ribbon tips, hair strands and garment seams represented, before considering its use in automatic inference.
