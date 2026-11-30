# V13.3.35 Resolution Comparison

The existing runner explicitly resizes the portrait and reference on a 16-pixel grid. The bundled Qwen vision processor can resize again and records patch-grid dimensions. Multiplying the spatial grid dimensions by the processor's patch size gives the effective encoder pixel dimensions. The denoising pipeline separately derives VAE conditioning image sizes from the requested output area and each image's aspect ratio. Increasing only the external portrait edge can therefore change the VAE size of both images even when the external reference dimensions are unchanged. The run trace records both sources of resizing and the decoded output dimensions.

All arms keep the same profile, original input files, seed 42, true CFG 1.0 and the existing four-step Lightning adapter. The higher-resolution arm changes the portrait edge from 512 to 768 while leaving the reference edge at 384. There is no claim that enlarging a small source restores original detail.

For the boy, A preserved the source appearance better. Its SFace diagnostic was 0.955414 versus 0.942174 for B. B also changed the raw framing and distorted the checked shoulder fabric more. The requested output size genuinely changed the model's processing dimensions. The result does not support testing 768/512 or 1024 in this round.

| Fresh run | Source | External portrait / reference | Vision portrait / reference | VAE portrait / reference | Raw result |
|---|---|---|---|---|---|
| Boy A | 1312 × 1199 | 512 × 464 / 304 × 384 | 504 × 476 / 308 × 392 | 512 × 448 / 448 × 544 | 512 × 464 |
| Boy B | 1312 × 1199 | 768 × 704 / 304 × 384 | 756 × 700 / 308 × 392 | 768 × 704 / 640 × 832 | 768 × 704 |

Dimensions are width × height. The uniform source was 800 × 1024.

| Additional A run | Source | External portrait / reference | Vision portrait / reference | VAE portrait / reference | Raw result |
|---|---|---|---|---|---|---|
| Braids A | 390 × 508 | 400 × 512 / 304 × 384 | 392 × 504 / 308 × 392 | 384 × 512 / 416 × 512 | 400 × 512 |
| Earrings A | 512 × 640 | 416 × 512 / 304 × 384 | 420 × 504 / 308 × 392 | 416 × 512 / 416 × 512 | 416 × 512 |
