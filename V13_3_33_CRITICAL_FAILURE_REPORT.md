# V13.3.33 Critical FASHN Failure and School ID Quality

## 85338 face-loss investigation

A fresh cold FASHN run reused the authorized original, exact checked flat-lay reference, tops category, seed 42, guidance 1.5 and 30 steps. Its raw PNG SHA-256 was c3dfa8916969ce75b948c2a2aa83b7ec677fc7a4593bee8eb04125912412cff0, byte-identical to the archived resident failure. The failure does not require model reuse or CPU/GPU transfers. YuNet observed a usable face in the source and no face in either raw output. Corruption was visible in the decoded image before unpadding, matting or framing. The failure is confirmed at the generation stage. The particular source feature driving it remains unresolved.

Source decoding produced a 413 × 531 RGB image. The admitted caller supplies BGR to DWPose and retains RGB in the person tensor. The trace records EXIF orientation, detector-input SHA-256, body points, tensor shapes, normalization ranges, pose and garment hashes, category, seeded RNG states and the pre-unpad image. DWPose found 68 visible facial points and produced a nonblank 1 × 1 × 864 × 576 BF16 pose tensor spanning −1 to 1. The flat-lay branch supplies a dummy garment pose and the verified garment image. Recorded unpadding removed 62 rows at each end of the 576 × 864 decoded image.

Cold model load took 12.54 s. DWPose took 0.91 s, denoising 62.71 s, and try-on 63.88 s. Sampled device peak was 6,678 MiB. The new post-generation guard stopped before matting. No master or school ID crop was written. The raw output remains available as diagnostic evidence.

One fresh short-haired-boy control ran through the resident entry point. The two traces have identical garment tensors, category and initial CPU/CUDA RNG hashes. Cropping each pre-unpad image by its recorded padding exactly reproduces its raw pixels. The control reproduced its V13.3.30 raw PNG byte for byte, passed the face and framing checks, and produced a 384 × 480 px, 240 DPI review candidate. SFace diagnostic was 0.969477. FASHN load took 12.50 s, try-on 65.01 s, BiRefNet load and inference 12.57 s and 0.96 s, and device peak was 6,678 MiB. This was the first request in its resident session. The control remained review-required.

## Validation changes

School ID source intake uses admitted YuNet and SFace before GPU initialization. Missing, multiple or unusable detections and insufficient face resolution stop the job before generation. The same geometric checks run on raw generated results before matting or framing. An unusable output can be reviewed as raw evidence. The approval transition blocks its diagnostic, including the Redis-serialized false value. SFace remains diagnostic. A detector pass still requires human review for visible facial distortion.

## Other targeted cases

- **16584.png.** The archived raw image retained the original neckline. The source has 64.4 pixels below the face, about 0.22 face heights, little chest context and visible scan blur. The separate admitted DWPose source diagnostic localized both shoulders with unequal confidence, one below 0.60. The exact prior production pose tensor was unavailable. The shared garment reference is verified and succeeds on the boy control. This is an unsuitable intake example with failed replacement. Garment context has not been established as the sole cause.
- **18650.png.** The yellow ties are absent in the raw output, while both braids remain. The failure recurs around hair–garment boundaries, as it did in the previous blue-bow case. These examples do not establish an accessory ownership rule across photographs. No credible correction justified another FASHN or Qwen pass.
- **80228.png.** The matte has ten top-row samples at or above 35% and zero at or above 98%. The contact is consistent with fine hair or headband-edge detail and does not itself establish a clipped crown. Top-only padding still failed framing. The left/right padding trials met the geometric crop constraint but exposed occupied side boundaries at the shoulders. Framing remains review-required.

## Standardized school uniform feasibility

The existing flat-lay already provides a centered, pressed shirt with a straight button line, consistent check scale, navy collar and explicit badge placement. The previously approved boy photo shows that this input can yield a plausible fitted upper chest. Prior failures using the same reference show that it cannot enforce straight plackets, collar geometry, plaid continuity, old clothing removal, badge fidelity or accessory preservation. The parser-free FASHN fork consumes source RGB, person pose and flat-lay garment RGB together. Global guidance cannot independently suppress old shoulder shape and folds while preserving ribbons, hair and neck.

The smallest proposed FASHN feasibility experiment is a reference-only comparison. Prepare a school-specific, front-on upper-chest reference with a straight center line, undistorted collar and both shoulders, consistent plaid scale, and the exact approved badge and tie arrangement. Retain collar and sleeve context and sufficient neutral margin. Hold the source pixels, seed, steps and model settings constant, and inspect each full raw image before final framing. This can test whether stronger reference geometry improves the presentation. A tighter crop could conceal a failure and would not establish uniform fidelity.

A standardized upper-chest template offers explicit control over the collar, placket, plaid, badge and pressed appearance. It also requires reliable body and neckline registration and foreground ownership at shoulders, hair, ribbons and accessories. The current admitted models have not established that ownership reliably. A template remains a separately approved feasibility path with measured alignment and reviewed occlusion failures. No template implementation, garment overlay or replacement engine was added.

## Verification and remaining blockers

Exactly two fresh model runs were needed. 85338 remains unsuitable for automated delivery and the control remains a visually acceptable review candidate with residual placket irregularity. The other targeted cases used archived outputs and deterministic measurements. No seeds were changed and no new photographs were approved. The unexplained generation failure, tie and bow retention, original garment removal, and dependable collar and placket fidelity remain release blockers.

Thirty-eight focused tests passed. The cold and control WFP deny events were independently collected. The dedicated firewall rule was removed after execution and an elevated AuditPol readback confirmed No Auditing was restored. Production defaults, historical artifacts, the six frozen cases and the separate performance worktree were preserved.
