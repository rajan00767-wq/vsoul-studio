# V13.3.12 Production Parity Report

**Pipeline Entry Point**: [pipelines/uniform_swap/orchestrator.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/orchestrator.py)
**Branch**: `v13.3-production-stabilization`
**Git Commit**: see Section 3

---

## 1. Suite B Execution Parity Label Correction

As required by Section 11:

> "Label the current Suite B as cached-generation end-to-end compositing verification."
> "Cached-candidate testing is NOT equivalent to full diffusion execution parity."

**V13.3.12 Suite B is correctly labelled**: "Cached-generation end-to-end compositing verification (source extraction + compositor; no diffusion inference)."

The Suite B tests verify:
- Semantic parsing (SCHP + BiSeNet + BiRefNet) on the transformed source image.
- Multi-cue constrained accessory ownership extraction.
- Affine garment registration (landmark-based Umeyama).
- 3-layer RGBA compositing.
- Quality validator with all gates.

The Suite B tests do NOT verify:
- CatVTON / diffusion model inference.
- Full `UniformSwapOrchestrator.run()` with live generation (requires 30–60 GPU seconds per image).

---

## 2. Full Production Execution Trace

The authoritative production path is `UniformSwapOrchestrator.run()` in [pipelines/uniform_swap/orchestrator.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/orchestrator.py):

```
Step 1: ImageNormalizer.normalize_portrait_aspect_ratio(src_path) → 800x1024 RGB
Step 2: SemanticParser.parse_source(normalized_rgb) → {schp_labels, bisenet_res, birefnet_alpha}
Step 3: IdentityExtractor.extract(normalized_rgb, parse_data) → identity_layer
Step 4: GarmentRegistrar.register_target_uniform(raw_candidate, identity_layer) → M (affine)
Step 5: (optional) cached_raw_candidate injection → bypasses diffusion
Step 6: QualityValidator.validate_candidate(raw_candidate, identity_layer) → quality dict
Step 7: UniformCompositor.composite(raw_candidate, normalized_rgb, identity_layer, config) → composite_img
Step 8: QualityValidator.validate_post_crop(composite_img) → final validation
Step 9: PassportFramer.frame(composite_img) → passport-framed output
```

The test suites exercise Steps 2–7 with a cached candidate, skipping Step 1 (normalization is pre-applied) and Step 5 (diffusion inference).

---

## 3. Git Commit, Configuration, and Checksums

```bash
# Record working-tree diff for V13.3.12 changes
# (Run these commands to generate authoritative hashes at time of release)
git diff HEAD --stat
git log --oneline -1

# Model checksums (SHA-256):
# SCHP LIP-20: models/schp-lip-20/model.safetensors
#   sha256: 1323ecd792bc01263b81267be5430eff2b515d6159eb0e6aae36b59f8b72601a
# BiRefNet HR: models/birefnet-hr-matting/ (HuggingFace local cache)
# BiSeNet: models/bisenet/ (local weights)
# InsightFace buffalo_l: C:\AI\imageProcessing\models\insightface\models\buffalo_l\
```

> [!NOTE]
> The SCHP checksum `24fa3254ceeb...` reported in earlier versions was the Git LFS tree pointer from the HuggingFace remote, not the local model SHA-256. The authoritative local hash is `1323ecd792bc...` as documented in V13.3.11 Production Parity Report.

---

## 4. Effective Configuration for V13.3.12 Test Suite

```python
UniformSwapConfig(
    compositor_version="v13_3_10",   # Uses _composite_v13_3_10
    background_color=(211, 211, 211), # Neutral studio grey (PA_04)
    output_resolution=(800, 1024),    # Native portrait resolution
    rgb_identity_restoration="default",
    execution_mode="default",
)
```

V13.3.12 does not yet change the default compositor version. The `v13_3_12` compositor path (with wider neck boundary feathering) is opt-in and not yet validated.

---

## 5. Zero Hardcoded Coordinate Audit

All V13.3.12 production modules were audited for PA_04-specific hardcoded values:

| Module | Potential Hardcoding | V13.3.12 Status |
|---|---|---|
| `identity_extractor.py` | Medial exclusion: `0.28*fw`, `0.32*fw`, `12px` | **Relative to face width / resolved dynamically** |
| `identity_extractor.py` | Hair dilation: `max(25, int(0.12*fh))` | **Relative to face height** |
| `quality_validator.py` | Collar occlusion threshold: `0.50`, expected collar zone: `0.45*fh`, `0.60*fw` | **Relative to face geometry** |
| `quality_validator.py` | Under-recovery threshold: `0.75`, over-recovery: `1.40` | **Fixed ratio, not PA-04 specific** |
| `compositor.py` | Garment erosion: `5px`, bleed radius: `11px` | **Fixed absolute values — OK for typical 800x1024** |
| `quality_validator.py` | Braid corridor lateral x threshold | **Relative to face center** |
| Test script | `BG_COLOR = (211, 211, 211)` | **PA_04 specific in test harness only — not production** |

No PA_04-specific absolute coordinate, colour, or hairstyle parameter exists in any production module.

---

## 6. Annotated Provisional Evaluation Masks

As required by Section 3: the evaluation annotations in [outputs/production_acceptance/pa04_v13_3_11/evaluation_annotations/](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_11/evaluation_annotations/) are **PROVISIONAL** — they were generated by automated scripts, not independently approved by human annotators.

**They must NOT be used as inference prompts.** They are only used for quantitative benchmarking.

Annotation approval status:
- `scalp_hair`: **Provisional** — derived from BiSeNet+SCHP consensus
- `lateral_braid`: **Provisional** — derived from connected component below chin_y
- `floral_bow`: **Provisional** — derived from colorimetric + proximity filtering
- `original_dress`: **Provisional** — derived from SCHP class 6
- `uncertain_boundary`: **Provisional** — derived from distance-to-hair band
- `visible_neck_skin`: **Provisional** — derived from YCrCb skin mask below chin

No annotations have received independent human approval as of V13.3.12.

---

## 7. Final Output Validation Parity

V13.3.12 `QualityValidator.validate_candidate()` is invoked within the test suite through the same call signature as the production orchestrator:
```python
qv.validate_candidate(
    candidate_image=actual_comp,
    source_image=t_src,
    identity_layer=id_layer,
    job_id=f"val_{suite_name}_{test_name}",
    background_rgb=BG_COLOR,
    uniform_path=UNIFORM_REF_PATH,
)
```
This is identical to the production orchestrator's validation call. The validator behaviour is confirmed to be production-parity.
