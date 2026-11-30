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

All four candidates matched their registered hashes and were screened against both file and decoded RGB hashes for the recorded frozen cases. They have prior development exposure. The authorized checked flat-lay reference matched the original FASHN receipt. Alternate references have not been qualified for this intake. The V13.3.24 experiment's WFP cleanup removed its isolated outbound rule. No V13.3.25 generations ran. A fresh scoped run requires current WFP evidence, with baseline artifacts kept read-only.

## Actual uniform reference comparison

The four-view comparison places the authorized source and actual checked flat-lay beside the frozen raw and white images. The flat-lay has a navy pointed collar, a narrow button placket, a light-blue plaid grid crossed by navy and red lines, and a chest pocket and badge. FASHN reproduces the broad collar shape, palette and grid. In the visible chest, the placket bends and changes width below the neck, with slanted top closure geometry. Plaid intersections are locally distorted around that area. Only one full front button is visible in the output. Total button count and badge fidelity remain unverified because the relevant garment areas extend beyond the crop.

The thin bright inner-collar accents already appear in the raw FASHN output, so BiRefNet did not introduce them. The actual reference also has thin light accents along the inner collar. The source wears a much broader pale-blue collar and a black, gray and white checked garment. There is no conclusive direct match between those source features and the narrow bright accents. Treat the accents as uncertain garment-edge or highlight rendering. The irregular placket is a visible geometry deviation from the reference. No neck patch, source overlay or new segmentation annotation was applied.

The frozen raw preserves the broad hair outline, overlapping locks and bindi. The white master preserves those features visually. The single frontal control does not establish preservation of braids, thin ribbons, earrings or glasses. The five-case evaluation needs paired source-to-raw and raw-to-white comparisons to attribute those errors independently.

## Pose evaluation

The geometry-only prototype fits noncoplanar 3D-to-2D correspondences with OpenCV SQPnP and refines the reprojection residual. It reports the number of supported landmarks, yaw, pitch, roll and reprojection RMSE. It requires supplied camera intrinsics and a reference specific to the correspondences. YuNet eye-line and face center, visible DWPose shoulder slope and the crown from a registered matte remain separate 2D observations. Shoulder slope does not supply torso yaw, and the current eye landmarks do not establish gaze. [OpenCV pose fitting](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)

Six tests passed. Five noiseless synthetic known-angle configurations recovered the supplied rotations within 0.0001°. On 256 synthetic projections with independent 1 px noise, the 95th-percentile absolute errors were 2.26° pitch, 2.24° yaw and 0.95° roll. Reprojection RMSE had a 95th percentile of 1.58 px. Those results hold for the authored synthetic geometry, known intrinsics and the specified perturbations. They do not establish real-photo angle accuracy, camera uncertainty, or a calibrated human facial reference.

The route skips correction only with independent calibration and when the full uncertainty interval lies within caller-supplied limits. The truncated brief did not specify a correction method for other poses. Those cases return review-required. Actual camera-facing status still needs an authorized known-angle set, a verified commercially permitted 3D facial reference with matched DWPose landmark definitions, and real calibration.
