# V13.3.36 Professional School ID Quality Finalization

The operator approved the exact badge-free reference for controlled testing. Three fresh runs compare that reference with the archived V13.3.35 results. Approval was limited to the reference asset. Photographs and production promotion require separate review.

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

The cached boy previews and the new qualified previews remain review required. Three background colors or two finishing methods are variants of the same input photograph. Historical V13.3.35 results remain in the archive, including the rejected earrings output. Production GPU latency and throughput remain untested.

Normal Windows passed all 40 selected regressions. The four narrow prompt, validation and finishing suites also passed 11 tests in the restricted shell.

## Controlled reference results

| Case | Visible badge or lettering, V13.3.35 → V13.3.36 | SFace cosine, prior → fresh | Aligned cheek contrast, prior → fresh |
|---|---|---:|---:|
| Earrings | Visible crest → clear checked pocket | 0.947457 → 0.940512 | 3.341 → 2.855 |
| Yellow braid ties | None → none on visible fabric | 0.913540 → 0.917415 | 6.434 → 6.188 |
| Short-haired boy | None → none on visible fabric. Expected badge area largely outside the frame. | 0.955414 → 0.956917 | 6.469 → 7.478 |

The approved clean reference resolves the observed crest-copy failure on the earrings portrait. The face and smile remain recognizable, with mild extra smoothing in the measured cheek region and a small decrease in diagnostic similarity. Both earrings and the recognizable hairstyle remain. The target navy collar, blue checked fabric and straight placket replace the white shirt and original tie. The new pocket plaid has a slight offset at the seam.

The braid case retains the yellow ties, both braids, earrings and necklace. The model still softens source skin grain and fine strands. The original green polo is no longer visible. The boy retains a recognizable expression and hairstyle and shows a neat collar and continuous neck and shoulders, with minor plaid bending at the shoulders. Thin bright inner collar edges persist on the boy and braid raws. The three outputs follow the no-tie profile. There is no clear visible source clothing residue in the full fresh photographs. Exact textile pattern reproduction remains unverified.

| Run | Component loads (s) | Prompt encoding (s) | Denoise (s) | Decode (s) | Total (s) | CUDA allocated / reserved (MiB) | Peak device sampled (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earrings | 37.06 | 22.24 | 77.84 | 7.31 | 252.03 | 5539.02 / 5580.00 | 5930.10 |
| Braids | 36.00 | 22.28 | 75.78 | 7.02 | 235.33 | 5530.42 / 5556.00 | 5906.10 |
| Boy | 39.17 | 22.18 | 77.28 | 8.01 | 239.49 | 5560.01 / 5610.00 | 5960.10 |

The totals include admission, staging, GPU smoke and diagnostics in isolated runs on the RTX 5050. Archived and fresh source copies, model dimensions and all matched generation claims were verified. The small sample supports using the clean reference for broader authorized development validation. Production acceptance remains open for facial texture, fine-edge and crop handling, broader uniform fidelity, and measured server latency and throughput.

The boy passed wider school ID framing and has three review-only previews plus their existing-finishing comparisons. The earrings and braids results have full-frame masters and edge panels. The earrings case failed the configured face-resolution gate, and the braid crop would cut visible hair. These abstentions do not count as delivered previews. None of the photographs was approved.

All three Qwen processes and the BiRefNet finishing process have matching WFP deny evidence. Windows audit policy was restored to No Auditing and the temporary outbound rule was removed. The same local component admission was used throughout.
