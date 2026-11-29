# V13.3.18 token ownership

The audit uses frozen, approved development baselines and their independently reviewed masks. The reference labels are consulted only after token selection. B and C are regenerated mask policies on the cached baseline input. Those source caches do not include the failed portrait's prompt-specific edit map, so the pilot proxy uses confirmed clothing and invalid-domain exclusion for the editable input.

D requires every pixel of a full 16×16 token to have supported, opaque source face, hair or ear ownership. Either parser can veto clothing. Source neck, edit support, uncertainty and padding veto the entire token. There is no fractional weight and no image-space erosion. The 230/255 matte confidence cutoff is reused from the earlier support convention. It is a mask eligibility criterion and does not alter a delivery threshold.

| Pilot aggregate | Hard B | Weighted C | Conservative D |
| --- | ---: | ---: | ---: |
| Protected face pixels | 539,879 | 587,229 | 544,186 |
| Protected hair pixels | 410,649 | 584,188 | 369,222 |
| Protected neck pixels | 0 | 90,911 | 0 |
| Protected pixels intersecting reviewed garment | 2,175 | 8,975 | 2,020 |
| Protected head / parser garment mixed tokens | 199 | 352 | 0 |
| Protected head / nonopaque mixed tokens | 0 | 423 | 0 |
| Protected tokens neighboring parser cloth, neck or invalid area | 376 | 979 | 179 |

D keeps about 92% of face and 58% of hair pixels across these caches. It protects only 0–515 pixels in each reviewed accessory, including zero in both braid ties. This is a meaningful reduction in known garment and neck conflict relative to C. The 2,020 pixels of overlap with independent garment review show that semantic consensus and token geometry cannot certify source ownership. A token-level neighbor count is a risk proxy and cannot establish the full VAE receptive field.

On the archived failure, D selects 1,216 of 3,200 tokens. The earlier B and C select 1,222 full tokens, with 266 additional fractional tokens in C. Removing the old target-warp validity filter produced zero changes to the D protected footprint on this source. Current replay code takes validity from the normalized source canvas.

The installed CPU Qwen VAE was probed with the archived source crop at 96×96. Replacing one 16×16 input tile affected all 35 other packed tiles in deterministic encoder posterior mode at mean absolute latent difference above 1e-5. The edited tile changed by 1.396 on average and the largest other tile by 0.334. This is one controlled crop and no diffusion. It demonstrates nonlocal influence on that crop and does not estimate a universal receptive-field radius.
