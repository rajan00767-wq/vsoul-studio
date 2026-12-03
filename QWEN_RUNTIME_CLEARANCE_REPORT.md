# Qwen runtime clearance and encoder resolution review

## Decision

**Held.** The exact application runtime review is `outputs/production_acceptance/v13_3_41/qwen_artifact_admission.json`. It requires an approved decision and no outstanding blocks. All seven weight files listed in it matched their approved evidence digests on this host. These comprise the four primary encoder shards, official VAE, four-step Lightning adapter, and pinned 2511 GGUF. The excluded companion encoder stayed excluded. The artifact decisions and release manifest were preserved.

| Requirement | Evidence and remaining gap |
| --- | --- |
| Restricted imports | The working checkout had already removed the eager InsightFace monkeypatch, but HEAD still contained it. This checkpoint includes that removal. The active CPU identity checker uses YuNet, SFace, and MediaPipe. |
| Offline application runtime | The school runner now specifies local-only loading in the encoder and diffusion calls, and the CPU processor probe used local files and offline variables. Existing WFP evidence covers a separate V13.3.41 host experiment. A cold start and missing-artifact repeat of the **same browser/Redis runtime** under OS egress denial are still missing. |
| Complete distribution evidence | The current installed package versions and local notice digests were inventoried. This fills some blank license metadata with tangible notices, including GGUF and bitsandbytes MIT notices and the safetensors Apache-2.0 notice. The installed tokenizers 0.22.2 distribution has neither a license field nor a packaged notice in its dist-info. The review still lacks a complete signed-off runtime/dependency and native binary notice bundle, including CUDA and transitive libraries. The exact model configuration and tokenizer/processor files must be tied to that same released runtime bundle. |
| Qualified identity and pose | The archived review has null yaw and pitch and no qualified identity gate on the authorized example. Its two enhancement outputs were visually rejected, and it contains zero fresh Uniform Swap approvals. This task's CPU checks accepted the exact source against itself with SFace cosine 1.000, rejected a different person at 0.163, and rejected a face-free input. Those controls do not qualify yaw, pitch or a newly generated portrait. |

References are the existing pinned model provenance and license ledger, V13.3.41 artifact review, result JSON, visual decisions and WFP evidence. No decision was set manually and no exemption was introduced. The evidence is insufficient for release or the requested fresh generation.

## Actual encoder preparation

The shared school-uniform caller does not override the runner's 600×800 generation request, 576-pixel generation cap, default 256-pixel encoder cap, or `preserve_reference_aspect=False`. The application aligns generation to 432×576 and resizes the source and garment reference to that canvas with Lanczos. Consequently, the default encoder cap produces 192×256 from the 3:4 canvas. The cap is a configurable runner argument with a hardcoded default and a secondary maximum of 512. The source and garment currently share both encoder limits. The code comments tie the cap to visual tokens and low VRAM.

The isolated worker passes the resized files to Diffusers `encode_prompt` and the installed Qwen image processor. Its patch size is 14 and spatial merge size is 2. It adjusts image dimensions to multiples of 28, so 192×256 becomes 196×252 internally and yields 63 merged visual tokens per image. Separately, Diffusers prepares VAE conditioning from the 432×576 image list, using the requested generation area and nearest multiples of 32. For a 3:4 canvas this is 448×576. A separate built-in condition image resize is used for prompt handling in the general Diffusers path, but this app supplies embeddings already produced by the isolated encoder. None of these observations proves what the historical 19590 run's missing image files contained.

## CPU resolution candidates

The test ran the installed local processor on two-image inputs, with the garment at 192×256 for each measurement. The additional source candidates resize directly from the upload using aspect-preserving fit inside the named box, with no upscaling. The detailed fixture is a cached 1076×1580 audit photograph. These are CPU-prepared image files and processor outputs. No model generation was used.

| Source | Candidate | Prepared source | Processor source | Source visual tokens | Registered cheek HP RMS |
| --- | --- | --- | --- | ---: | ---: |
| 19590 | Current | 192×256 | 196×252 | 63 | 1.1051 |
| 19590 | 288×384 box | 288×375 | 280×364 | 130 | 1.8779 |
| 19590 | 384×512 box | 384×500 | 392×504 | 252 | 2.4529 |
| 19590 | Native | 390×508 | 392×504 | 252 | 2.6968 |
| Detailed fixture | Current | 192×256 | 196×252 | 63 | 0.6518 |
| Detailed fixture | 288×384 box | 262×384 | 252×392 | 126 | 0.7932 |
| Detailed fixture | 384×512 box | 349×512 | 336×504 | 216 | 0.9657 |
| Detailed fixture | Native | 1076×1580 | 1064×1568 | 2,128 | 1.8800 |

Cheek high-pass RMS measures contrast, noise and interpolation effects as well as detail. The processor probe's token totals include its test text and are not production sequence measurements. On the detailed fixture, the 384×512 candidate uses 5.25 MB of processor pixel tensors against 2.37 MB now. Total probe sequence length goes from 347 to 500, implying roughly 2.08× the quadratic attention term if materialized. Native uses 41.2 MB and more than 2,400 total tokens on that fixture, exceeding the app's 1,024-token conditioning target. These are relative CPU and sequence estimates, not GPU peak measurements.

The next candidate is a **portrait-only 384×512 fit**, keeping the garment at its existing cap. It preserves more measured source detail at a much lower visual token count than the larger fixture's native size. It changes both portrait aspect preservation and sampling resolution, which would need a controlled live identity/garment assessment. The frozen production settings were left in place.

## Active acceptance and delivery

Studio Uniform Swap output now enters operator review with a candidate preview and empty delivery URL/path. The existing explicit checksum-bound approval flow publishes the download and makes the job eligible for approved ZIP delivery. The review preview hides the browser download control. Direct PNG download now preserves the uploaded filename stem. The development finishing cache cannot short-circuit a uniform job into delivery. The delivery checks cover cancellation, an unapproved preview, explicit approval and ZIP inclusion. The current browser exposes preview/status, while approval uses the existing operator helper.

One real Edge submission received HTTP 200 queue acceptance, then the actual Redis worker in isolated database 14 returned `COMMERCIAL_RELEASE_BLOCKED`. New diffusion calls: **0**. No fresh VAE RGB, inference timings, generated face crop, or final school-ID portrait were produced. The frozen backgrounds, Mandarin instructions, framing, 300 DPI, and disabled reconstruction were preserved. Live photographic realism, accessory retention, uniform fidelity, and cross-job photographic isolation remain unqualified.

## Regression

The complete suite finished with 775 passed, 134 failed, and 6 skipped. All 134 failing IDs matched the previous full run. The focused suite passed all 14 tests. Python compilation, browser script syntax, and staged whitespace checks passed.
