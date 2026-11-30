# V13.3.36 Professional School ID Quality Finalization

The proposed badge-free reference is ready for operator inspection. The three controlled Qwen generations are pending approval of that exact file. The evidence archive contains the V13.3.35 originals and results and the new cached diagnostics and school ID previews. It contains no fresh V13.3.36 Qwen result.

The guarded comparison reuses Qwen Image Edit 2511 GGUF, the existing four-step Lightning adapter, seed 42, true CFG 1.0 and the 512/384 portrait/reference settings. It verifies the archived prompt and the approval hash, then reuses the original source intake. Run order is earrings, yellow braid ties and short-haired boy. The approved reference is the only intended inference change. FASHN remains the secondary engine. No hybrid refinement, higher-resolution run, new model or production change was made.

## Facial texture and neckline

The comparison uses YuNet eye landmarks to align original, Lanczos-resized and raw portraits at a common 192 × 190 display size. The boy also has a finished-crop measurement. Cheek high-frequency contrast includes real texture, noise and interpolation, so use it alongside the images.

| V13.3.35 case | Original cheek contrast | Resize only | Raw Qwen | Finished crop | SFace diagnostic |
|---|---:|---:|---:|---:|---:|
| Boy | 11.701 | 6.295 | 6.469 | 7.319 | 0.955414 |
| Yellow braid ties | 24.045 | 19.860 | 6.434 | — | 0.913540 |
| Earrings | 13.747 | 2.862 | 3.341 | — | 0.947457 |

Resizing explains much of the measured local frequency change in the boy and earrings samples. The braid case contains substantial further change in the raw model image. Its original contains visible fine grain, so the contrast difference includes loss of source grain. The raw-versus-resize difference includes all of Qwen's generation and VAE stages. An isolated VAE round trip was not performed, so the evidence cannot allocate that difference between denoising and VAE reconstruction. No separate sharpening or enhancement was applied to the cached diagnostics. Final interpolation changes apparent contrast but cannot account for texture already missing in the raw. No prompt-specific cause has been isolated.

A pale line follows the inner V of the new collar/placket in the raw boy and braid photographs, before background processing. It is consistent with a generated seam or highlight. The boy's old denim opening could influence the generated contour, but the source crops do not establish material carryover. In the braid case the line does not have the source polo's green fabric color. No skin or garment pixels were replaced to hide it.

## Dispositions and runtime

The cached boy previews remain review required. The V13.3.35 braid raw remains review required. The V13.3.35 earrings raw failed garment fit due to its visible crest and is included only as evidence. Three color variants share one historical generation. The V13.3.36 CPU diagnostics took about 1.4 seconds on this machine. Prior Qwen 512/384 runs took 233.19–258.69 seconds with sampled peak device memory of 5906.10–5960.10 MiB on the RTX 5050. This version has no new Qwen runtime or VRAM measurements. Production latency and throughput remain untested.

The comparison uses the previously admitted local Qwen, Lightning, BiRefNet and YuNet artifacts. The evidence includes the previously reviewed Qwen and BiRefNet manifests. The CPU diagnostics did not run either generative inference or new matting. The new isolated WFP scope has been prepared but not activated. No frozen case was executed.

After reference approval, compare the complete raw outputs by source and report visible crest, fabric continuity, collar and placket, neck and shoulders, skin and accessories. Retain only visually qualified previews in review. Production promotion requires broader authorized validation.

Normal Windows passed all 39 selected regressions. The four narrow prompt and validation suites also passed 10 tests in the restricted shell.
