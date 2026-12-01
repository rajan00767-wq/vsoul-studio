# V13.3.39 Source Detail Preservation

The archived A uses a full-frame Lanczos resize to a 512-pixel long edge rounded to a 16-pixel grid. The experimental source planner preserves the full width and top edge and trims lower garment context only. YuNet estimates the face extent. The candidate keeps half a face height below its box where available and requires a measured 7% increase in conditioned face height before visual screening. The 7% trigger is a bounded experiment parameter, not a general quality threshold. The original remains byte-identical.

| Case | Original size | Crop trial box (left, top, right, bottom) | Original face height | Baseline conditioned face height | Trial conditioned face height | Decision |
|---|---|---|---:|---:|---:|---|
| 68226.png | 390 × 508 | [0, 0, 390, 423] | 227.68 px | 232.84 px | 266.92 px | Compared B crop-only and C crop plus exposure. Crown, shirt and shoulders remain available. |
| 11.jpeg | 1172 × 1568 | [0, 0, 1172, 1450] | 756.06 px | 262.79 px | 276.75 px | Hold the full source. The 5.3% gain fell below the experiment trigger. |
| 8.jpeg | 1268 × 1599 | [0, 0, 1268, 1472] | 790.98 px | 254.41 px | 273.88 px | Hold candidate. The 7.7% gain does not justify the loss of central garment context. |

The conditioned face boxes, not just their heights, are in preparation.json. The source crop itself performs no warp. Both the archived and trial resize use the existing independent 16-pixel rounding, so the horizontal and vertical scale differ slightly, by about 1.8% and 1.7% respectively for 68226.png. Output photographs and comparisons should not be treated as exact geometric identity measurements.

The admitted Qwen wrapper can pass explicit width and height to the pipeline while the text encoder processes the supplied portrait tensor. The trial therefore keeps the archived 400 × 512 generation canvas and unchanged uniform reference. External portrait conditioning changes from 400 × 512 to 480 × 512 with the same long edge. Effective vision grid and VAE conditioning still vary with input aspect ratio. The system cannot attribute the result solely to the number of encoder patches. The active pre-encode path uses the vision processor's own resizing. The bundled image pipeline uses output area and each conditioning image's aspect ratio for VAE size. No 768 or 1024 experiment was run.

The source-only preview of C used a bounded .22 luminance-guided gain on the original-resolution selected crop before downsampling. Neutral evidence was unavailable, and no white balance, denoising, sharpening or local contrast changes were applied. No post-Qwen enhancement was stacked on the fresh comparisons. No subject or garment geometry was reconstructed.

## Measured 68226 Qwen dimensions

| Arm | External portrait / uniform reference | Effective vision portrait / reference | VAE portrait / reference | Output |
|---|---|---|---|---|
| A archived | 400 × 512 / 304 × 384 | 392 × 504 / 308 × 392 | 384 × 512 / 416 × 512 | 400 × 512 |
| B crop | 480 × 512 / 304 × 384 | 476 × 504 / 308 × 392 | 448 × 480 / 416 × 512 | 400 × 512 |
| C crop + exposure | 480 × 512 / 304 × 384 | 476 × 504 / 308 × 392 | 448 × 480 / 416 × 512 | 400 × 512 |

Effective vision dimensions use the observed preprocessor grid times its 14-pixel patch size. VAE tensors are reported width × height here. Shapes and archive claim records are included. The independent VAE-only reconstruction completed under the admitted offline scope.

## VAE-only reconstruction

The admitted Qwen float32 CPU codec reconstructed the posterior mode from the measured preprocessed portrait tensor. No transformer, diffusion, sampler steps or garment generation were used in this diagnostic. The encode and decode brackets isolate the codec from the earlier source resize and from subsequent editing.

| Case | RGB mean absolute error, 8-bit scale | Aligned cheek detail before → after | Codec time |
|---|---:|---:|---:|
| 68226 A | 0.82 | 6.904 → 6.550 | 23.65 s |
| 68226 B | 0.79 | 7.396 → 6.940 | 17.31 s |
| 11 A | 1.25 | 5.821 → 5.423 | 15.98 s |

There is measurable modest codec softening before any garment generation. It does not explain the much larger source-to-conditioning contrast change in 11.jpeg (22.472 → 5.821 from V13.3.38), nor the altered eye and face appearance of B and C compared with A. The round trip does not measure reconstruction of sampled edited latents, so it does not uniquely attribute all raw changes to denoising. Final previews use lossless export to avoid JPEG differences in this comparison. Diagnostic face crops use comparable eye alignment and display size.
