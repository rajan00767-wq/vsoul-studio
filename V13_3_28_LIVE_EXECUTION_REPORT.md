# V13.3.28 Live Execution

## Execution status

| Item | Result |
|---|---|
| Qwen artifact admission | Matched seven checkpoint SHA-256 hashes and 20 local configuration files against reviewed evidence. |
| Qwen CUDA smoke | Passed. The GGUF input projection returned a finite 1 × 1 × 3,072 tensor. Load and projection took 21.45 s. Peak torch allocation was 9.89 MiB for this smoke test. |
| Qwen pose-only photograph | Executed on the authorized source using four Lightning steps and seed 42. The head looks more frontal. Facial shape, symmetry and skin texture visibly changed. Reject for delivery and retain review-required status. |
| Live FASHN photograph | Fresh GPU run completed through `POST /api/uniform` with engine `fashn_live_review`. The worker returned `needs_review` and exported a passport crop. |
| Blue-bow correction | Remains rejected. Existing FASHN conditioning applies joint guidance to person and garment branches. The available controls do not independently protect bows and braid ties while removing the source shoulder fabric. No fresh blue-bow trial was warranted. |

## Implementation and verification

The isolated Qwen runner reuses the legacy CUDA streaming and CPU VAE functions through a shared module. It pins the existing primary encoder, GGUF transformer, VAE, processor, tokenizer, scheduler and four-step Lightning adapter. Loaders use explicit local paths. The isolated runner suppresses unused optional quantization discovery and permits PEFT to read only the parser distribution's entry-point text. Restricted parser module and checkpoint access remain guarded.

The existing `POST /api/uniform` contract accepts the separate `fashn_live_review` engine when `VSOUL_ENABLE_FASHN_LIVE_REVIEW=1`. The worker reuses parser-free FASHN, BiRefNet and existing framing, background and edge processing. It preserves the job ID and original filename and returns `needs_review` with a diagnostic preview. A generation claim, worker PID and verified raw-output hash are required. The default engine and cached review path are preserved.

Nineteen targeted tests passed. V13.3.24's fresh raw photograph and all 24 recorded V13.3.25 photographs and exports match their stored hashes. The pre-change checkpoint is `v13.3.28-pre-integration` at `7e73ef5`. The implementation checkpoint is `f3f6fdc`.

## Qwen pose-only findings

One face was observed in each photograph. Eye-line roll changed from +6.07° to −5.08°. SFace diagnostic cosine similarity was 0.737276. The clothing stayed blue, but its rendered surface changed. The resulting eyes appear more forward in the image. Independent gaze, yaw and pitch measurements are unavailable. The pose output is experimental and fails delivery review.

Encoder load plus prompt encoding took 15.37 s. The generation transformer load took 19.87 s, four-step denoising took 52.97 s and decoding took 5.96 s. The console creation-to-result interval was 157.62 s, including admission and the repeated smoke projection. Model load timing for the VAE and adapter was included in that interval. Device-wide peak was 5,710.10 MiB, with 5,345.19 MiB allocated and 5,360.00 MiB reserved by torch.

The competing development server exited before the pose run, leaving 7,910 MiB free. The dedicated host returned Winsock denial 10013. WFP Event 5157 records 4614888 (control), 4615182 (smoke), 4615512 (pose A, PID 27484) and 4615823 (FASHN, PID 32748) match the scoped host and outbound destination.

## Live FASHN results

Job `cf812840-1140-4781-9bf3-275cca4f84d3` used the actual FastAPI multipart handler and shared review worker with an isolated in-memory queue. The existing production server and Redis were outside this check. The job progressed from queued through processing to needs-review. The final receipt preserved the uploaded filename `original.png` and left the delivery URL empty. The generation claim and result identify PID 32748 and confirm fresh generation with seed 42, 30 steps, guidance 1.5 and parser-free maskless flat-lay tops. Raw SHA-256 is `d6a3c183f7875c7de7fc581ff35ac8dcc82843ac7a3ae15f6ca5749087fcaa17`.

FASHN load took 9.50 s, pose detection 0.87 s, denoising 61.93 s, and full try-on 62.88 s. BiRefNet load took 11.56 s and matte inference 0.94 s. API launch-to-receipt took 96.31 s, including Windows worker start and export. Device peak was 6,690.10 MiB. SFace diagnostic cosine was 0.969477. The white API master passed pixel validation. Blue and green masters were rendered from the same fresh raw output and matte using the existing compositor and validated against the selected colors. The white passport export is 413 × 531 px at 300 DPI.

The original shirt was visibly replaced. The head silhouette and neck read naturally in the passport crop, and the navy collar and checked cloth resemble the reference. Plaid bends around the shoulders, and the inner placket is less regular than the flat-lay reference. The framing pass permits a diagnostic export and the job remains review-required.

The raw file is byte-identical to the V13.3.25 output for the same inputs and settings. The dedicated PID's 30-step sampler log, fresh generation claim and matching WFP event establish that this was a new GPU execution.

## Controlled pose experiments

The original input is 665 × 1,000 px. Each run uses the same image-only conditioning source resized with Lanczos to 336 × 512 px on a 16-pixel grid, the same output size, seed 42, true CFG 1.0, the same local BF16 Qwen encoder and GGUF denoiser, the same streaming block setting and the existing CPU VAE path. The generation is a full image edit. Frontalizing the head requires inferring previously occluded facial detail. The low working resolution, VAE round-trip and global generative edit are plausible contributors to texture and geometry drift. The A-to-B comparison tests prompt wording while keeping the original four-step adapter and schedule. The B-to-C comparison changes both the adapter and step count together.

Experiment A used this prompt.

> Adjust only the head and natural neck orientation to face the camera. Keep the same person, neutral expression, mouth, natural skin tone and texture, hairstyle, clothes, shoulders, lighting and background. Preserve the original portrait composition and every visible accessory.

Experiments B and C use this prompt.

> Correct only the head orientation toward a natural front-facing studio portrait. Preserve the original person's recognizable facial geometry, eye shape, eye color, eyebrow shape, nose structure, lips, jawline, facial proportions, natural skin texture, expression, age, hairstyle, clothing and accessories. Do not beautify, smooth, reshape or symmetrize the face. Maintain natural neck and shoulder anatomy. Preserve the original background and lighting as closely as possible.

The local eight-step adapter matched the publisher's Apache-2.0 file metadata and SHA-256 `a9e81a58a78f260f67b337a6f615e8fa4cd3bc79847c77b7d61a581b789b1ba8`. [LightX2V eight-step checkpoint](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/blob/main/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors)

Existing routing remains in place for direct use of frontal portraits and deterministic OpenCV correction of reliable in-plane tilt. Out-of-plane Qwen results remain diagnostic. Extreme or uncertain pose and identity degradation require review. The FASHN run used the original approved boy portrait.

Experiment B yielded SFace diagnostic cosine 0.723866 and eye-line roll −4.34°. The head points more toward the camera. The output regularizes the eye contours and face outline, changes the original nose and jaw contours, and smooths skin texture. The blue clothing and dark hairstyle are recognizable, with changes to the fabric and hair details. Reject for delivery.

B took 4.54 s for encoder load, 17.65 s for encoder load plus prompt encoding, 21.72 s for transformer load, 0.32 s for VAE load, 2.81 s for adapter load, 52.31 s for denoising and 5.28 s for decoding. Total execution was 171.46 s and sampled device peak was 5,746.10 MiB. WFP record 4615854 matches PID 27332. The experiment runner checkpoint is `755b9de`.

Experiment C yielded SFace diagnostic cosine 0.719693 and eye-line roll −3.46°. The head looks more frontal and the neck alignment is plausible. The original eye openings, nose, lip contours and jaw remain visibly altered, and skin texture is smoothed. The dark hair and blue clothing remain recognizable, with fine strand and fabric differences. Reject for delivery. One face was detected in every image. Yaw, pitch and gaze have no calibrated readings, and there is no SFace threshold in the review decision.

C took 3.61 s for encoder load, 14.75 s for encoder load plus prompt encoding, 18.91 s for transformer load, 0.29 s for VAE load, 2.89 s for adapter load, 85.66 s for denoising and 5.36 s for decoding. Total execution was 195.77 s and sampled device peak was 5,746.10 MiB. WFP record 4615892 matches PID 30908.

Both additional experiments failed visual identity preservation. The eight-step run also cost 33.35 s more denoising time than the revised four-step run. Pose experiments are closed for this cycle. No Qwen result entered the FASHN route.

All fresh GPU processes have separate scoped Windows deny evidence. After the last process exited, Cleanup removed the outbound rule and restored the original Filtering Platform Connection setting. A separate elevated AuditPol CSV read returned exit code 0 and confirmed No Auditing, with neither success nor failure auditing enabled.
