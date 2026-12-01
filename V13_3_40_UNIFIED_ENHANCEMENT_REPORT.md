# V13.3.40 Unified Professional School ID Enhancement

Two fresh Qwen Image Edit 2511 generations compared unified uniform and light/clarity instructions against the exact V13.3.37 uniform-only archive for each same source. The historical sources and badge-free reference hashes, seed 42, four-step Lightning adapter, CFG 1.0, full-source resize, external dimensions, encoder grid, VAE input shapes and generation dimensions matched. The experiment changed only the dynamic prompt. The Qwen branch remains opt-in and the previous production defaults stay in place. The supplied brief ended mid-sentence in the performance section, so the established production-server and development measurements remain separate.

The dynamic prompt retains school badge and tie settings and the REMOVE policy for personal neck jewelry. It adds balance of mild underexposure and unwanted casts, localized clarity of existing detail and preservation of original facial structure, expression, complexion and accessories. It explicitly excludes added inner uniform layers. The experiment makes no second generative pass, source tilt or facial restoration change.

| Case | Cheek median luminance, source / A / B | Aligned cheek detail, A → B | Original-to-raw SFace, A → B | Raw disposition |
|---|---:|---:|---:|---|
| 68226.png | 64 / 80 / 88 | 9.615 → 11.311 | 0.961052 → 0.930624 | Uniform fail. |
| 11.jpeg | 176 / 192 / 195 | 5.155 → 4.038 | 0.966391 → 0.951357 | Qualified for a finishing comparison only. |

**68226.png.** The underexposed face brightened modestly, but still appears dim. Skin color remains warm without a neutral target from which to infer accuracy. Both eyes, clear-rim glasses, facial hair and overall identity remain recognizable, but face appearance has drifted from the source relative to A. The prompt introduced broad white strips around the inner collar. The source's white garment makes carryover possible, but the raw neither identifies this as residue nor proves that it represents a newly invented shirt. The strips are absent from the approved reference and A. The raw therefore failed uniform review. No matting or crop was used to hide it.

**11.jpeg.** The face remains recognizable, with the bindi, both red earrings, expression and shoulder connections visible. The target collar and placket are plausible, badge-free and free of a visible added white insert. The face appears slightly slimmer and smoother than A. Local contrast changed from 17.1 to 8.0 and aligned cheek edge detail declined. A three-code median luminance gain and altered texture provide no material clarity improvement. Neither the cheek statistic nor SFace alone determines identity or photographic quality.

Both generated backgrounds became lighter despite the preservation request. That indicates scope drift in the Qwen edit. Background removal is evaluated through the existing admitted BiRefNet stage only. A was preferred in the overall comparison. The failed uniform and absence of a meaningful improvement on the second portrait did not justify the conditional 9.jpeg run. No prompt tuning or further model generation was attempted.

## Finishing and framing

Only the raw-qualified 11.jpeg used BiRefNet. A single registered matte produced white and blue variants. The V13.3.38 experimental constrained solver returned a crop [33, -28, 368, 391] without manual coordinates. The original filename, 384 × 480 dimensions and 240 DPI were verified. The end-to-end finishing run was 28.54 seconds, including 19.78 seconds loading, 1.55 seconds matting and 0.58 seconds crop/export. CUDA peak allocated and reserved were 3208.60 and 4400 MiB.

At school ID size the crop retains the crown, face, bindi, both earrings and upper-chest uniform. A light fringe persists around fine hair on blue. At raw (110,54), the partial alpha is 0.443 and raw RGB is (187,188,188). The same point is (101,147,195) in the full-size blue master before final resampling. Bright edge RGB contributes through soft alpha. Without an independent reference matte the RGB/alpha error split is uncertain. Alpha was left intact. The archive includes raw/alpha/white/blue close-ups and identical-crop lossless A/B comparison panels. The automatic preview is comparison evidence and has no operator approval.

## Runtime and decision

The two new Qwen workers took 250.11 seconds for 68226.png and 236.38 seconds for 11.jpeg. Both peaked at 6018.10 MiB sampled device memory on the RTX 5050. Matching WFP event and Winsock denial evidence was verified for both generation workers and the finishing worker. The temporary rule was removed and the original audit policy restored. All 62 selected Windows regressions passed.

The unified prompt produced zero material professional improvements out of two comparisons. Keep the archived uniform-only results as the review controls. A separate enhancement-only experiment is defensible only on fresh suitable photos with clearly measurable mild exposure needs and a deterministic comparator. The current results do not justify adding a routine second Qwen pass. Production performance, quality and deployment remain unvalidated. Frozen cases and the performance worktree remain untouched.
