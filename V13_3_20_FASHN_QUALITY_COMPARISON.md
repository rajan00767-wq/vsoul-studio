# V13.3.20 FASHN quality comparison

The enlarged comparison uses the exact archived source, unprotected Qwen, conservative Qwen and pixel-space preview. The unprotected image changes the hairstyle and face. The conservative run keeps more of the head and introduces jaw and hair steps. The pixel preview leaves source clothing at the collar. These are rejected controls.

| Local archived pose | Yaw | Pitch | Roll | ArcFace to source |
| --- | ---: | ---: | ---: | ---: |
| Source | 1.25° | −7.13° | −1.29° | 1.000 |
| Unprotected Qwen | 0.35° | −5.57° | −1.45° | 0.793 |
| Conservative Qwen | 1.19° | −7.18° | −1.50° | 0.990 |
| Pixel-space preview | 1.28° | −6.93° | −1.33° | 0.996 |

These are 3D-model angle estimates and five-point landmark results on a single portrait. Iris gaze, independent body yaw and accepted frontal shoulder posture are unverified. A better pose score cannot override identity and garment errors.

The raw maskless FASHN image scored 0.9935 ArcFace, 0.0030 landmark RMSE in interocular units, and RGB channel MAE of 1.81 face and 1.82 hair at the source coordinates. Its yaw, pitch and roll were 1.32°, −7.35° and −1.50°, or 0.06°, 0.22° and 0.21° absolute changes from the source. DWPose 2D shoulder tilt moved from −0.94° to 0.53°. Shoulder tilt does not certify frontal torso direction.

Visual review found a continuous neck and recognizable original hair with none of the earlier rectangular or translucent neck patches. The old broad pale collar is gone visually. A thin bright inner collar edge and a dark placket transition remain uncertain, and plaid contrast and fine line fidelity are softer than in the reference. Exact source clothing leakage, sleeve fidelity beyond the portrait crop and independent accessory retention are unverified. No reuse of earlier neck overlays was needed to obtain the raw output.

The only alternate was publisher parser-masked conditioning at the same 30 steps, seed and resolution. ArcFace was 0.9915, landmark RMSE 0.0039, face and hair RGB MAE 2.27 and 2.53. Yaw, pitch and roll were 1.48°, −6.91° and −1.53°. Image-space shoulder tilt was 1.62°. It retained a continuous neck but produced stronger plaid warping and an uneven, open placket. Maskless remains the better local prototype. Neither cleared the full uniform and camera-facing review, and no independent diffusion batch was submitted.
