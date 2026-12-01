# V13.3.37 Adaptive School ID Framing

The opt-in profile keeps 384 × 480, 240 DPI, the wider V13.3.36 crop settings and the existing face-resolution gate. Dimensions, DPI, headroom and chest preference are configurable. It uses YuNet face observations and the existing face-connected matte envelope. The crown and face must fit, neck and shoulder context requires recorded visual review, and the crop reserves upper-chest space. The planner allows peripheral braid ends and clothing to leave through the bottom. A reviewed accessory split by a crop boundary still requires review. The recorded accessory boxes are visual checks for the cached examples, not automatic recognition.

| Cached case | V13.3.36 disposition | V13.3.37 disposition | Original / conditioned / raw face height |
|---|---|---|---:|
| Short-haired boy | Wider crop passed | Same crop coordinates [53, -28, 447, 464]. Crown, face, shoulders and upper chest retained. | 547.8 / 215.8 / 227.6 px |
| Yellow braid ties | Crop withheld because braid ends extended below it | Crop [57, -9, 372, 385] retained both ties, face, crown, neck and shoulders. Braid ends remain in the matte and full master. | 179.8 / 184.8 / 182.4 px |
| Earrings | Crop withheld for face resolution | Held at CPU intake. The original face meets the 160 px criterion, the planned preprocess does not. No final crop. | 171.3 / 141.4 / 144.0 px |

The CPU intake binds the review to source bytes and detects a face on the original and on the actual locked Lanczos resize. Original resolution shortfall rejects at intake. A shortfall specific to preprocessing returns an actionable profile or source-framing review. A generated defect still gets its own post-generation check. The current replay does not change Qwen preprocessing, reduce the face gate, or enable a production route.

White, blue, green, custom HEX and transparent variants reuse one registered raw and matte per case. The replay uses existing finishing, keeps the experimental RGB correction separate, and verifies background registration, original filename, dimensions and DPI. In the braid comparison the ends are visible on the full master and cropped in the preview. Both yellow ties and the necklace remain visible. Earrings and fine hair remain in the earrings master. Fine edge fidelity remains limited by the registered matte, with a faint rim visible on darker backgrounds. The school ID previews remain review required.

CPU intake, framing and export timings are in framing_metrics.json. Cached replay did not launch Qwen, BiRefNet or a GPU worker. Prior-phase inference and isolation evidence is carried as provenance.

## Coordinate-free cached experiment

The original renderer uses one connected foreground component from the crown through a lower band derived from the eye position and face height. The component includes the connected shirt and pigtails. Its horizontal extremes therefore treated shoulder flare in 68226.png and the edge-reaching lower pigtail in 78990.png as mandatory head width. The failure is an envelope classification error on registered alpha, rather than evidence that either case lost its crown.

The experimental retry starts only after the existing head geometry holds the crop. YuNet eye, nose and mouth landmark ordering must be plausible. A scale-relative lower-head estimate starts at the mouth and adds 8% of face height. It stays inside the original envelope and face box. Full face containment, crown support, headroom and the existing crop constraints still apply. The retry abstains if it would cut foreground support in the original upper band at the sides. That guard protects visible edge detail without assuming that RGB or alpha classifies earrings, ribbons or hair. The replay did not use manually entered accessory boxes or boundaries. Full raw and crop photographs were reviewed afterward to assess ears, glasses, clips and hair ties. The factor was explored on these cached controls and is unvalidated elsewhere.

| Cached case | Existing as-run result | Coordinate-free replay | Observation |
|---|---|---|---|
| 78990.png | Assisted | Review required | Estimated boundary at y=274 still gives an incompatible headroom or centering result. Existing reviewed preview remains valid. |
| 68226.png | Assisted | Experimental pass | Estimated boundary at y=267 recovers the same crop [1, -18, 400, 481]. Glasses, ears, crown, both shoulders and upper chest remain visible. |
| 75260.png | Automatic | Existing automatic pass | Original crop [40, -4, 363, 400] retained. |

Existing DWPose receipts from V13.3.25 report landmark support and shoulder tilt, but lack registered raw keypoint coordinates for these three photographs. Shoulder landmarks could corroborate where garment widening starts. Even the available 68 facial points and shoulder angle in the historical boy example give no crown silhouette, ear occlusion or accessory extent. YuNet likewise provides face anchors without semantic boundaries. DWPose was not run on this cohort, so no measured DWPose recovery or fusion result is claimed.

One of the two previously assisted crops was recovered. Overall cached replay was 2/3, with one hold. Historical automatic framing remains 1/3 and assisted framing 2/3. Keep the experimental retry out of the default path pending independent validation. Uncertain results remain in review. The combined CPU replay, previews and lighting comparison took about 0.8 seconds. No model inference requiring GPU was run and no fresh GPU measurements were made.

## Optional exposure comparison

The cached 68226.png foreground was lifted with a small OpenCV luminance-guided RGB gain. The same factor applies to all three channels at each pixel, tapers toward highlights and cannot clip a channel. Alpha, crop, background and geometry are unchanged. The median 8-bit face-box luminance increased from 65 to 72. Skin tone, glasses, hair and checked garment remained visibly consistent in the comparison. It brightens the visible source detail and does not restore lost texture or correct severe shadows. The original finish remains the default. Neither image received operator approval.

All 53 selected Windows regressions passed, including the new exposure and side-support abstention tests. The experimental outputs remain separate from the accepted cached previews.

## Fresh SPENCER framing result

All six raw-qualified new JPEGs were tested without manual boundary coordinates or accessory boxes in the automatic measurements. The existing planner and the previously frozen fallback both abstained on all six. Even when the fallback narrows the head envelope, the preferred crop height can imply a width larger than the raw frame. This makes crop feasibility a separate bottleneck from lower-head classification. Shoulder or peripheral hair contact added an independent guard reason in 10.jpeg, 12.jpeg and 14.jpeg.

All six were subsequently finished using existing human-reviewed crop controls, with the full face and required features kept in view. The assisted crops preserve original JPEG names, dimensions and DPI. Automatic baseline, coordinate-free retry and assisted parameters are recorded separately. The prior cached trial remains separate and the fallback remains experimental. No additional lighting experiment was run on these adequately exposed fresh cases.
