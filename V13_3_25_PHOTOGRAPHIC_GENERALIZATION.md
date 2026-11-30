# V13.3.25 photographic generalization and pose

## Frozen control

The V13.3.24 checkpoint and all four photographic artifacts were rehashed in place. The fresh raw PNG and archived F0 still share the same digest. The baseline lock pins the checkpoint, image hashes, evidence archive and sampling options. It preserves the observed 7.88 s model load, 62.38 s try-on and 10.74 s matte/export stages, 6,686.10 MiB peak sampled device memory and 0.958875 diagnostic SFace score. These are historical measurements. [Frozen baseline lock](V13_3_25_BASELINE_LOCK.json)

## Five-case intake

| Requested slot | Selected asset and status |
|---|---|
| Boy with short hair | Reduced pilot `pilot-2956c4c3ca236ec2`, `casual_shirt.png`. This is distinct from frozen PA_11. |
| Girl with long hair | Reduced pilot `pilot-c4b24da06340d85c`, white-ribbon `image(9).png`. The user confirmed permission for full-portrait V13.3.25 evaluation. Retain the source watermark in the evidence original. |
| Girl with braids and ribbons | Reduced pilot `pilot-e9c53862cae6c1bb`, blue bows and braid ties. The original registered upload path is absent. The selected copy matches both the registered PNG and decoded RGB hashes. |
| Portrait with glasses or accessories | Reduced pilot `pilot-f3e347666b311d00`, supplemental pink bow `image(8).png`. This fills the accessory condition. |
| Visibly non-frontal portrait | Pending a distinct authorized non-frozen source. |

All four candidates matched their registered hashes and were screened against both file and decoded RGB hashes for the recorded frozen cases. They have prior development exposure. The authorized checked flat-lay reference matched the original FASHN receipt. Exactly four fresh parser-free FASHN outputs and four BiRefNet passport export sets completed. A single V13.3.25 outbound rule covered the batch, with separate denied control, FASHN and matte-process events. The fifth slot remains outside this execution. V13.3.24 artifacts were read-only.

## Fresh photographic review

| Case | Source and flat-lay versus FASHN raw | Raw versus BiRefNet and passport |
|---|---|---|
| Short-haired boy | Face and short-hair outline are close to the source. The neck is continuous. Both navy collar points and plaid are present. The placket opens into a V and appears less regular than the reference. A pale blue inner-neck detail is source-like, but its origin is unverified. | White master retains the visible hair and garment shape. The passport shows collar and head with a tight upper margin. |
| White ribbon | Face, long hair and a recognizable white ribbon survive in the raw. The collar is uneven and opens deeply. The check grid bends and a strip of the white original dress remains at the lower body, outside the main tops region. The reference's exact button count is unverified. | Matte retains the visible ribbon loops and tail in the full master. Light strands and ribbon boundaries have low contrast against white. The passport crop excludes some right-side ribbon and lower hair. |
| Blue bows and braid ties | The braids, bindi and earrings are visible. FASHN converts the upper blue bows into large navy fabric shapes and changes both beaded ties. Black-and-white original check remains on both outer shoulders. The central checked shirt is distorted around the placket and pocket. These failures already exist in the raw. | Matte retains the generated shapes. The passport does not recover original bows, ties or shoulder garment detail. |
| Pink bow | Raw preserves a recognizable pink bow, hairstyle, face and bag. The checked top has navy cuffs, visible buttons and a recognizable badge. Original pink skirt remains below the top. Fine detail is limited by the small source face. | The white master retains the bow. The passport crop clips its top and enlarges a low-resolution face. Assess this as a framing issue, with the passport output kept for review. |

These are visual observations. No manual segmentation, garment overlay, neck reconstruction or new compositing was used. Differences outside the top region are recorded separately from upper-garment leakage.

## Fresh runtime and diagnostic identity

The FASHN model loaded once in 7.89 s and BiRefNet and the face provider loaded once in 8.46 s. The per-image measured sum includes try-on, raw write, matting, export and diagnostic scoring. Shared loads and the separate DWPose observation pass are excluded from that sum. Times are seconds and sampled FASHN board memory is in MiB.

| Case | Pose | Denoise | Try-on | Matte | Export and diagnostics | Measured sum | Board peak | SFace raw / white |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Short-haired boy | 0.51 | 61.48 | 62.05 | 1.15 | 0.23 | 63.46 | 6,672.10 | 0.96948 / 0.96825 |
| White ribbon | 0.05 | 61.66 | 61.74 | 0.71 | 0.24 | 62.76 | 6,672.10 | 0.97077 / 0.97304 |
| Blue bows and braid ties | 0.05 | 62.29 | 62.39 | 0.73 | 0.25 | 63.40 | 6,672.10 | 0.95693 / 0.95703 |
| Pink bow | 0.05 | 65.84 | 65.92 | 0.72 | 0.17 | 66.85 | 6,681.76 | 0.99346 / 0.99194 |

BiRefNet reserved 4,400 MiB peak PyTorch VRAM for each case. The scores are uncalibrated diagnostics. Nine focused regression tests passed.

## Actual uniform reference comparison

The four-view comparison places the authorized source and actual checked flat-lay beside the frozen raw and white images. The flat-lay has a navy pointed collar, a narrow button placket, a light-blue plaid grid crossed by navy and red lines, and a chest pocket and badge. FASHN reproduces the broad collar shape, palette and grid. In the visible chest, the placket bends and changes width below the neck, with slanted top closure geometry. Plaid intersections are locally distorted around that area. Only one full front button is visible in the output. Total button count and badge fidelity remain unverified because the relevant garment areas extend beyond the crop.

The thin bright inner-collar accents already appear in the raw FASHN output, so BiRefNet did not introduce them. The actual reference also has thin light accents along the inner collar. The source wears a much broader pale-blue collar and a black, gray and white checked garment. There is no conclusive direct match between those source features and the narrow bright accents. Treat the accents as uncertain garment-edge or highlight rendering. The irregular placket is a visible geometry deviation from the reference. No neck patch, source overlay or new segmentation annotation was applied.

The frozen raw preserves the broad hair outline, overlapping locks and bindi. The white master preserves those features visually. The single frontal control does not establish preservation of braids, thin ribbons, earrings or glasses. The five-case evaluation needs paired source-to-raw and raw-to-white comparisons to attribute those errors independently.

## Pose evaluation

The geometry-only prototype fits noncoplanar 3D-to-2D correspondences with OpenCV SQPnP and refines the reprojection residual. It reports the number of supported landmarks, yaw, pitch, roll and reprojection RMSE. It requires supplied camera intrinsics and a reference specific to the correspondences. YuNet eye-line and face center, visible DWPose shoulder slope and the crown from a registered matte remain separate 2D observations. Shoulder slope does not supply torso yaw, and the current eye landmarks do not establish gaze. [OpenCV pose fitting](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)

Six tests passed. Five noiseless synthetic known-angle configurations recovered the supplied rotations within 0.0001°. On 256 synthetic projections with independent 1 px noise, the 95th-percentile absolute errors were 2.26° pitch, 2.24° yaw and 0.95° roll. Reprojection RMSE had a 95th percentile of 1.58 px. Those results hold for the authored synthetic geometry, known intrinsics and the specified perturbations. They do not establish real-photo angle accuracy, camera uncertainty, or a calibrated human facial reference.

DWPose found one person and 68 in-frame supported facial landmarks in every original and raw image. The white-ribbon case's eye-line roll was −4.40° in the source and −5.10° in the raw. Shoulder tilt was −15.41° and −17.42°. That disagreement does not establish a shared in-plane tilt. All four cases remained review-required for yaw, pitch and gaze.

MediaPipe's static canonical mesh is a candidate under the upstream Apache-2.0 project. Its 468 vertices do not share the COCO-WholeBody 68-point indexing. A usable fit needs verified anatomical correspondences, ideally stable eye corners and nose landmarks, with contour points down-weighted under yaw and known-angle real-photo testing. No mesh or additional weights were run. [Canonical face geometry](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/face_mesh.md) [MediaPipe license](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) [COCO-WholeBody landmark definitions](https://github.com/jin-s13/COCO-WholeBody/blob/master/README.md)

In the fixed synthetic example, ±15% focal changes shifted pitch or yaw by at most 0.18°. An 18 × 24 px principal-point shift biased them by about 1.5° despite a 0.09 px reprojection RMSE. A 10% face-width mismatch shifted yaw by 3.35°. These are sensitivity checks only. They show that a small residual cannot independently qualify a pose estimate.

Routing now supports A skip, B corroborated expanded-canvas roll correction, C a gated pose-only candidate, and D review-required. No correction ran on the four baseline comparison cases. Qwen Image Edit 2511 remains held for this route. Nineteen of 21 active configuration and tokenizer files matched the publisher's pinned Git blob IDs. The local processor tokenizer differs and the local converted transformer configuration has no byte-identical file at that published path. A qualified moderate-pose input and independently verified preservation of identity, skin, expression, hairstyle, accessories, and neck and shoulders are also required for an experiment. [Pinned Qwen publisher snapshot](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)
