# Halo diagnostic production integration

## Frozen experiment

The original `halo_diag_19590` result recorded one Qwen inference in 132.39 seconds, SFace cosine 0.830, zero exact `#6DBEE7` pixels, the Mandarin collar, and clear braid-to-neck gaps. The archived `outputs/halo_diag_19590_qwen_raw.png` is 432×576 RGB and already contains the exact selected backdrop RGB(4,126,246). The archived 600×800 foreground is `outputs/production_acceptance/halo_diag_19590/09_transparent_output.png`. The original native VAE RGB was unavailable for this replay.

The Phase 2 diagnostic entered `_replace_flat_border_background_strict` and returned early into `_normalize_qwen_raw_background` when `VSOUL_PHASE2_PLANNER_ENABLED=1` (commit `c9b9a90`). Commit `df7b0f4` tightened the face hole fill above the jaw. The integration extracts this same calculation without changing its thresholds.

1. Feed native decoded RGB to the existing BiRefNet background-removal service with its default guided-matte configuration and default conditional SCHP fusion. Consume its alpha channel and keep the native decoded RGB as the colour source.
2. Threshold alpha at 128 and flood-fill from an exterior, zero-padded corner to find enclosed holes. Set hole alpha to 255 only inside the face guard. The YuNet interocular path requires distance above 5 px and uses center `(w//2, int(0.34h))` with radii `int(1.05 × interocular_px)`. The existing fallback ellipse uses center `(0.5w, 0.36h)` and radii `(0.16w, 0.18h)`.
3. For rows at and below `int(0.82h)`, fill between the first and last alpha >48 when the row has more than `int(0.30w)` such samples. This is the frozen lower garment fill.
4. Sample the original backdrop from the median of the two top corners, each `max(4, min(20, h//20, w//20))` pixels square. Erode `alpha > 4` once with a 5×5 elliptical kernel. For alpha <254 or pixels outside the eroded core, multiply alpha by `clip((RGB_distance - 8) / 72, 0, 1)`. Outside the core, set alpha to zero where distance is below 120.
5. The native inspection render uses `decoded_rgb + (1 - corrected_alpha) × (target_rgb - sampled_rgb)`, rounds and clips to bytes, and sets original alpha ≤4 to exact target RGB. Delivery recovers straight RGB from `decoded_rgb - (1 - corrected_alpha) × sampled_rgb`, keeps zero-alpha pixels clear, and resamples premultiplied RGB and alpha together before applying the chosen backdrop.

## Execution paths

| Entry point | Previous behaviour | Integrated behaviour |
| --- | --- | --- |
| Browser Enhance and Bulk | Both submitted to `/api/qwen/enhance` and entered the Redis worker's `qwen_enhance` branch. Decode normalization and a later conditional strict pass could both run. The caller framed the flattened RGB and saved it under the upload's format. | Both enter the same handler, pass requested dimensions to the shared Gradio enhancement function, review decoded identity, and finish the native decode once. The worker returns a PNG and the browser uses its PNG download extension. |
| Browser Uniform Swap | `/api/uniform` queued `engine=qwen-image-edit`. The Phase 2 worker used the single-pass collar-aware generator, while the unflagged worker entered the older Uniform Swap orchestrator. The older Gradio uniform route called a different uniform generator with multiple downstream background correction and overlay stages. | Browser Qwen Uniform Swap explicitly enters the one-pass Phase 2 generation path with either the uploaded reference's general instruction or the selectable Mandarin prompt. The compatibility `/api/qwen/uniform-swap` endpoint and Gradio Uniform Swap use the same shared finish. |
| Existing direct pipeline and review modes | Direct legacy tools and FASHN review have their own caller contracts. | Explicit Qwen browser jobs and the Phase 2 worker branch use the frozen route. Historical direct entry points and FASHN review retain their existing contracts. |

The uniform path carries forward the Phase 2 worker's existing generator arguments. It uses `build_qwen_uniform_prompt(collar_type)`, garment-only extraction with the original reference fallback, Qwen Image Edit 2511 Q4_K_M, the existing four-step Lightning file selection, FlowMatch Euler, CPU VAE decode, positive-only effective CFG 1.0, the runner's existing job-derived seed policy, and the runner's default conditioning limits. Output dimensions are passed to finishing separately from generation dimensions. The original experiment's per-run seed and full GPU invocation manifest were unavailable. Transparency uses a white conditioning backdrop and an RGBA deliverable. A failed uniform identity check rejects delivery. The successful production finish has one matte, one alpha-aware resize and one export, with no strict border correction, rematting, foreground overlays or generation retries downstream.

## Artifact contract and replay

- `<job>_vae_decoded_rgb.png` is saved immediately after VAE decode in native dimensions.
- `<job>_background_normalized_raw.png` is the native-size inspected normalized RGB produced by the integrated route. The historical `<job>_qwen_raw.png` remains a compatibility artifact and its state depends on the caller.
- The selected PNG uses the requested dimensions and 300 DPI. The opaque variants are composed after resampling from the same alpha as the transparent output. A wider aspect crops the lower canvas inside the source image to avoid revealing previously clipped shoulder edges as vertical seams.

The replay used the saved RGBA portrait and made zero Qwen calls. At both 600×800 and 413×531, all five PNGs have 299.9994 DPI in PNG physical-resolution metadata and zero exact `#6DBEE7` pixels. Every fully clear pixel in the exported alpha maps to exact selected RGB in the opaque exports. The transparent export has 126,142 fully clear pixels at 600×800 and 59,634 at 413×531. Visual review covered the Mandarin collar, hair contours, braid-to-neck gaps and shoulder edges at both sizes.

| Variant | Result |
| --- | --- |
| White | RGB `#FFFFFF` |
| Blue | RGB `#047EF6` |
| Green | Browser green RGB `#77BF91`. The older archived green variant used `#00B140`. |
| Custom | RGB `#E6F0FA` |
| Transparent | RGBA PNG |

The actual files are in `outputs/production_acceptance/halo_diag_19590/production_replay/{600x800,413x531}`. The worker replay exercised both priorities of `/api/qwen/enhance`, plus `/api/uniform` with the Mandarin selection and Phase 2 flag off. All three reached `done`. That replay used a fake queue store, a stubbed generator and the saved foreground.

## Photographic acceptance

Facial texture still appears overly smooth on the saved portrait. The central crown reaches row 0 at both sizes, so the measured headroom remains 0% against the existing school-ID profile's 6% default target. Adding blank space to this clipped crown would expose the cutoff. A first framing audit of nine corrected V13.3.44 cached foregrounds measured 4.0–7.5% headroom, giving the next phase unclipped material for a 6% target test. Texture attribution on the Mandarin portrait still needs a matched source/native decode pair. The replay applied no synthetic detail or source-face overlay. In the 600×800 blue replay, 50,922 near-opaque central face pixels changed by at most one RGB level per channel relative to the cached straight RGB. Luminance high-pass RMS in that region was 4.258 before composition and 4.246 after. This localizes the visible smoothing to the cached input for the replay.

## Regression

The complete `pytest tests --tb=no -q` run completed with 768 passed, 134 failed, 6 skipped and 19 passing subtests. The pre-change comparison reproduced 133 of those failing test IDs. The one unmatched result was the FASHN exact-conditioning test, skipped in the baseline copy because its fixture path was absent. When pointed at the same fixture, it passed in isolation on both trees. The isolated baseline copy uses a different test root, so its aggregate counts are not directly comparable. Focused background, canonical compositing and school-ID tests completed with 25 passing. The browser script syntax check, Python compilation and staged whitespace checks passed.
