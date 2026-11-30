# V13.3.27 uniform quality and camera pose

V13.3.27 adds a conservative cached edge-color processor, a camera-correction handoff gate, and an opt-in FastAPI worker adapter for cached FASHN review. All four V13.3.25 case artifacts and the V13.3.24 baseline rehashed against their existing receipts. The original V13.3.26 framing and compositing behavior is preserved. No changes went to the performance worktree or frozen cases.

## Uniform and accessory disposition

The blue-bow failure remains rejected. The generator changed the upper bows and braid ties, retained black-and-white shoulder textile, and distorted the new placket and plaid. V13.3.26 ruled out geometric clipping. The current FASHN guidance scales a joint conditional branch. Person RGB, person pose, garment RGB and garment pose share its dropout mask. Varying guidance cannot isolate garment strength or designate an accessory to protect.

Existing SAM2.1 Tiny evidence is insufficient to admit an ownership intervention. Even reference-prompted Tiny achieved 89.15% aggregate IoU and 50.55% ribbon-tail recall. The strongest automatic B4 arm achieved 72.17% owned IoU, passed zero of 15 positive cases, and lost a blue braid tie. Automatic geometry and a segmentation mask do not independently establish garment versus accessory ownership. No repeated SAM run, accessory overlay, fresh FASHN generation or undocumented sampler change was justified. A future bounded trial requires independently verified preservation of both bows and both ties, disappearance of the original shoulder checks, alignment to the actual reference collar and plaid, and intact neck and face. [Archived SAM model benchmark](V13_3_13_ALTERNATIVE_MODEL_BENCHMARK_REPORT.md) [Archived instance discovery](V13_3_13_INSTANCE_DISCOVERY_REPORT.md)

| Portrait | Disposition |
|---|---|
| Short-haired boy | Development review candidate. Cached replay preserves the earlier framing improvement. |
| White ribbon | Reject automatic delivery. Collar opening and full ribbon retention remain unresolved. |
| Blue bows | Reject. FASHN altered accessories and retained original shoulder checks. |
| Pink bow | Reject passport export. Original face resolution is below the existing enlargement gate. |

## Camera pose and Qwen admission

The user's attached portrait was registered for local pose-only evaluation. Its file hash is distinct from the recorded frozen cases and four pilot originals. The admitted CPU detector observed one face with confidence 0.897 and eye-line roll of +6.07°. The image has visible out-of-plane rotation. Calibrated yaw, pitch and shoulder agreement remain unavailable, so the delivered route is D review-required. No gaze or 3D orientation was inferred from the eyes.

The A/B/C/D handoff keeps acceptable frontal RGB unchanged, uses the existing expanded-canvas transform only for corroborated in-plane roll, and permits pose-only editing only after runtime admission, input qualification and independent verification. Acceptance requires improvement in pose and preservation of identity, expression, natural skin tone, hairstyle, accessories, original clothing and neck/shoulders. A failing or missing check returns review-required before the FASHN handoff.

The exact local GGUF, VAE, four primary encoder shards and 4-step Lightning LoRA rehashed against the previous publisher-reviewed values. The processor tokenizer and active transformer config inherit the resolved V13.3.26 provenance. The companion encoder was excluded. Installed dependency versions were inventoried without importing Qwen. The existing Qwen pipeline's package initialization imports InsightFace and its model calls do not enforce a local-only boundary for this candidate. The current path therefore fails isolated runtime admission. No Qwen correction ran. This is separate from the uncalibrated angle on the supplied photo. [Pinned Qwen publisher snapshot](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

## Background edges and application

The opt-in edge experiment modifies a partially transparent pixel only when nearby opaque and clear colors predict its observed mixture. It preserves alpha and pixels at or above 99.5% opacity. The four cases changed 93–1,370 RGB pixels with a maximum change of nine codes per channel. White, blue, green and transparent validation passed for all before/after outputs. Full images and matched enlarged details are in the archive. The changes are localized. Residual ribbon and hair color spill remains visible, and no broad claim of halo elimination or improved accessory geometry is made. The existing arbitrary HEX compositor is unchanged.

The FastAPI uniform worker recognizes the existing form field engine value fashn_cached_review only with VSOUL_ENABLE_FASHN_CACHED_REVIEW=1. It verifies source and garment identity, the cached raw and matte hashes, and the generation process's WFP receipt. It creates a job-scoped diagnostic while retaining the original filename and queue lifecycle, then sets needs_review without a deliverable URL. A cache miss fails explicitly. The cached branch does not import the legacy inference pipeline or use the GPU. The default is disabled. A real cached adapter invocation produced an RGBA-compatible delivery preview in testing. The production server was not restarted or exercised through the legacy stack.

Sixteen focused tests passed, covering edge color bounds, opacity, guarded routing, the cache adapter, framing and frozen integrity. The cached adapter took about 0.08 s in its direct local execution. Cached edge replay took under one second per case. Fresh inference time and peak GPU memory were not measured in this round because no model inference ran on the GPU. The previous four-case FASHN try-on range remains 61.74–65.92 s and its highest sampled device memory was 6,681.76 MiB.
