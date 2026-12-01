# V13.3.39 Professional Enhancement

V13.3.39 evaluates editing a better-conditioned input rather than sharpening the historical output. Comparisons use a common white background and lossless final files. Eye-aligned crops are compared at the same size. Actual school ID previews and full-size raws remain distinct because the source crop can change Qwen composition. Similarity diagnostics use the full original source for all arms.

## Background and neckline attribution

A sample at raw (97, 70) on 8.jpeg has alpha 0.367 and RGB (14, 99, 152). Nearby opaque hair is approximately (4, 24, 48) and nearby clear background is (17, 144, 198). The raw blue contaminant is visible before compositing. The full-size white composite at that point is still blue-tinted at (167, 198, 217), before any final resampling. Final resizing can spread or soften the transition. The sampled near-color mixture misses the actual RGB by up to nine channel codes. Approximate nearest samples and a soft matte cannot establish whether the same alpha describes true hair translucency. The prior strict RGB trial selected zero pixels on this portrait. Keep the registered matte and existing restrained finishing. This study did not tune cleanup thresholds, alter alpha or remove hair.

The 7.jpeg source's shirt is open and checked, with exposed neck skin. The approved reference shows a continuous navy collar with no bright undershirt layer. The first raw has a solid white insert and the prompt retry has wider white inner strips. Those are not merely a narrow seam highlight and cannot be identified as old garment residue from the source. Source neckline geometry may contribute, but the evidence does not isolate it as the cause. Both failed raws, dispositions and reference are preserved in the historical neckline comparison. No further generation, fabric overlay or neck reconstruction was attempted for that case.

## Fresh raw comparison

| Arm | Raw face height | Original-to-raw SFace diagnostic | Cheek median luminance | Eye-aligned cheek detail proxy |
|---|---:|---:|---:|---:|
| A archived | 231.10 px | 0.96105 | 80 | 9.615 |
| B crop only | 244.07 px | 0.93236 | 81 | 10.816 |
| C crop + exposure | 239.05 px | 0.93971 | 87 | 10.974 |

Both new raws preserve a recognizable face, clear-rim glasses, beard, hair, collar, shoulders and badge-free uniform. The adjusted composition changes the face relative to the archived result. Some eye and face detail looks different, and the improved pixel count and stronger cheek detail signal do not establish preservation of more genuine detail. C is visibly a little brighter than B. It does not establish professional studio exposure or identity parity. The existing baseline remains a stronger identity control. On these results an enhancement model is not technically justified. The observed trade-off is upstream of deterministic finishing, and a model applied after changing or discarding facial information could invent texture. No new weights, memory or commercial eligibility claim is made.

## Final matched comparison

Admitted BiRefNet generated one matte per new raw. The V13.3.38 experimental solver produced viable review compositions for both. Each new crop preserves the crown, clear-rim glasses, ears, neck, shoulders and sufficient checked upper chest. B returned [0, -19, 400, 481] using an inferred landmark boundary. C returned [0, -18, 400, 482] without that fallback. No manual boundary was supplied. The separate A/B/C comparison uses the exact archived crop [1, -18, 400, 481], white background and lossless 384 × 480 PNG at 240 DPI. Blue hair-edge and shoulder close-ups use a fixed raw region. The white and blue output versions remain review-required.

At school ID size both new cases look recognizably like the source with intact glasses and natural collar/neck joins. B has a larger face footprint and slightly stronger apparent eye/cheek detail, but also altered appearance relative to the archived A. C is brighter than B and still dim for a studio photograph. Neither output demonstrates a material overall improvement. State changes from crop conditioning, reconstruction and editing cannot be distilled into a single sharpness measurement. Retain the archived control and optional pre-existing deterministic exposure as the lower-impact baseline for review.
