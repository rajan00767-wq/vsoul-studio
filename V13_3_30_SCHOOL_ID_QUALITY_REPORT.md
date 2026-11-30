# V13.3.30 School ID Photographic Quality

## Sunlight-only comparison

The user authorized the attached portrait for lighting only. Its normalized RGB digest differs from all nine sources in the existing protected-source list, including the frozen cases. The four-step Lightning run used seed 42, true CFG 1.0, the verified local Qwen 2511 stack and a 384 × 512 working image. Its prompt asked to preserve the face, expression, clothing, pose, framing and original background. No uniform or pose operation was selected.

**Rejected.** The hard facial shadow was removed. The eyes, nose and mouth were visibly re-rendered, freckles and skin texture softened, and the background changed. The yellow shirt remains recognizable. Eye-line roll changed from +0.93° to −2.47°. SFace cosine similarity was 0.687335 and is diagnostic only. There are no calibrated yaw, pitch or gaze measurements. Denoising took 53.39 s, decoding 5.76 s and the complete run 161.37 s. Peak device memory was 5,752 MiB. No output entered FASHN.

## Resident worker and application verification

The existing sequential queue retains individual jobs. The opt-in resident host reuses the admitted FASHN and BiRefNet models and moves their torch weights between CPU and GPU as needed. DWPose stays in the same process. A failed GPU request retires the resident host and leaves individual failure evidence. The next job can start a new host. The process-per-image route remains available, and the result path still verifies the worker claim and raw digest. No fallback silently replaces a photograph.

The actual `main.py` ASGI application ran on loopback under Uvicorn with Redis and an opt-in live-only route set. It used the application's existing sequential queue worker, job polling and approved-only ZIP routes. Legacy model routes were excluded in this mode. The multipart batch request uploaded one uniform reference and two named student photographs. School profile requested 384 × 480 px, 240 DPI, HEX `#E8F0F8`, 7% headroom and mild lighting. The production startup configuration was not used for the test.

Both jobs reached `needs_review` under resident PID 29336. Job IDs and uploaded filenames survived HTTP polling and Redis. Per-job generation claims, independent raw SHA-256 checks and the shared reference digest matched. Both output files matched the requested dimensions and DPI, with exact HEX color on fully clear source pixels. A ZIP request for only the two review jobs returned 404. Adding an independently marked synthetic approval fixture returned a downloadable ZIP containing only that fixture.

| Job | Worker elapsed | Try-on | Peak device VRAM | Disposition |
|---|---:|---:|---:|---|
| Short hair, cold | 88.65 s | 62.75 s | 6,670 MiB | Recognizable face and slight smile. Collar and plaid broadly match the target, with residual placket and shoulder distortion. |
| White ribbon, warm | 66.18 s | 61.70 s | 5,879 MiB | Smile, hair and white ribbon remain visible. The long tail reaches the crop edge and the irregular collar opening and strand edges need review. |

Batch HTTP upload-to-terminal-state was 158.13 s. Cold FASHN and BiRefNet loads consumed 7.57 s and 8.40 s. The warm job reused both models and instead spent 0.51 s and 0.23 s transferring weights to CUDA. Both ran all 30 FASHN steps. These are two different portraits. The 22.47 s elapsed gap does not isolate a speedup for an identical image. The resident host exited on application shutdown.

## Blue-bow garment correction

One diagnostic used Qwen 2511's existing multi-image conditioning. The archived FASHN result was the image to edit, the authorized original supplied accessory and identity references, and the flat-lay supplied garment geometry and texture. The four-step Lightning adapter used seed 42 and true CFG 1.0. This tested explicit image references instead of another global FASHN guidance sweep.

**Rejected.** The candidate recovered recognizable bright blue bows and ties and replaced much of the black-and-white shoulder check. The bow folds and lower tie contours still differ from the source. The placket and plaid are irregular, the old blue badge was recreated, and the background changed from white to navy. The face and neck were re-rendered. The original-to-output SFace diagnostic was 0.919725. Added runtime was 162.94 s with 63.88 s denoising and 5,984 MiB peak device memory. The case remains review-required and there is no automatic second pass.

## Pose routing

The existing deterministic expanded-canvas roll correction and review disposition are preserved. No suitable independently reviewed mild out-of-plane student portrait was established for a dedicated Qwen run. The new attachment was authorized for lighting only. The rejected substantial rotation trials were not repeated.

## Verification and remaining blockers

Twenty-four focused regressions passed. The sunlight and resident worker WFP denials were collected and matched to the process IDs. The final blue-bow host returned Winsock denial 10013. Automatic approval review reached its usage limit before the elevated WFP collection and cleanup command could run. The operator can finish both with the existing scoped script. Production release remains blocked on photographic review, including white-ribbon boundaries and complex uniform fidelity. The separate performance worktree and protected and historical evidence stayed outside the runs.
