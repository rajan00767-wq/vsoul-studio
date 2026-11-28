# V13.3.10 Production Parity and Checkpoint Verification Report

## 1. Executive Summary

This report certifies full architectural parity between the test suite implementations and the authoritative production modules in `pipelines/uniform_swap/`.

In V13.3.9, verification scripts occasionally diverged from production modules by using localized prototypes or hardcoded bounds. In V13.3.10:
1. All standalone test logic has been retired in favor of direct execution through `UniformCompositor`, `IdentityExtractor`, `SemanticParser`, and `QualityValidator`.
2. The production engine `_composite_v13_3_10` in `pipelines/uniform_swap/compositor.py` is established as the default production compositor (`compositor_version = "v13_3_10"`).
3. Cryptographic checksums of all models, baseline assets, and configuration files have been recorded.
4. A zero-hardcoding codebase audit confirmed that no PA_04-specific coordinates or thresholds exist in production code.

---

## 2. Production Architecture Audit

### 2.1 Authoritative Production Modules

| Module Path | Authoritative Class / Function | V13.3.10 Production Enhancement |
| :--- | :--- | :--- |
| `pipelines/uniform_swap/compositor.py` | `UniformCompositor._composite_v13_3_10` | 5px garment fabric under-lap, explicit `valid_domain` enforcement, zero background grey gap |
| `pipelines/uniform_swap/identity_extractor.py` | `IdentityExtractor.extract_semantic_hair_accessories` | Anatomical dilation scaling ($k_h = \max(25, 0.12\cdot f_h)$), loop closure proximity |
| `pipelines/uniform_swap/config.py` | `UniformSwapConfig` | Default `compositor_version = "v13_3_10"` |
| `pipelines/uniform_swap/quality_validator.py` | `QualityValidator.validate_candidate` | 4 new defect gates (`neck_collar_grey_gap`, `bottom_border_stretching`, `severed_braid`, `accessory_area_loss`) |

### 2.2 Execution Parity Verification
Both `scripts/run_v13_3_10_transformation_suite.py` and the master production orchestrator execute the identical call chain:
```python
# 1. Semantic Parsing
parse_res = semantic_parser.parse_source(src_rgb, job_id=job_id)

# 2. Identity Extraction with Anatomical Dilation
id_layer = identity_extractor.extract(src_rgb, job_id=job_id, parse_data=parse_res)

# 3. Occlusion-Aware Compositing with Fabric Under-Lap
comp_res = uniform_compositor.composite(
    raw_vae_img=raw_img,
    normalized_source_img=src_img,
    identity_layer=id_layer,
    raw_quality={},
    config=config,
    job_id=job_id,
)

# 4. Deterministic Defect Gating
val_res = quality_validator.validate_candidate(
    candidate_image=comp_res["composite_img"],
    source_image=src_img,
    identity_layer=id_layer,
    uniform_path=uniform_path,
)
```
Zero divergent branches exist between production execution and test verification.

---

## 3. Cryptographic Checksum Ledger

All model checkpoints, reference images, source portraits, and candidate renders have been verified and cryptographically fingerprinted:

```
Git Commit Hash:          a6f9fc2cd2a0048c79f53ab584ae9b198e75811a
SCHP LIP-20 Weights:      1323ecd792bc01263b81267be5430eff2b515d6159eb0e6aae36b59f8b72601a
BiRefNet HR Weights:      a5a4de698739ea5e0e8bbab28e1b293dde95092b87a442d566cbc585c53cef55
REF004 Uniform Reference: 3f2fd0983da790e8b0105b08c43b825aabffa816e232130ba2dfe2623d5a93b7
PA_04 Normalized Source:  a8a232bb3769810ede3d724a38f65231826d267b4ad421d344215a8464125ac1
PA_04 Raw Candidate:      221851887c7ce1999a8eb6f04689b82bee29e02c631f38266183bdc23b344897
PA_04 Composite (V13.3.10): outputs/production_acceptance/pa04_v13_3_10/suite_b_end_to_end/test_01_baseline/03_composite.png
```

---

## 4. Codebase Audit: Zero Hardcoded Coordinates

A complete AST and regex scan across all production modules (`pipelines/uniform_swap/*.py`) was conducted to enforce Section 3 of the mandate:

1. **Bounding Boxes & Coordinates**:
   - Zero hardcoded bounding boxes (e.g. `[380, 580]`, `[550, 720]`) exist in production modules.
   - All spatial boundaries are dynamically derived from facial landmarks ($f_{cx}, \text{chin}_y, f_h, f_w$) or neural segmentation masks.
2. **Accessory Dilation**:
   - Proximity dilation radius is dynamically scaled to $0.12 \cdot f_h$ based on the detected face height.
3. **Neck Opening Under-Lap**:
   - Fabric under-lap is performed using isotropic erosion (`cv2.erode(cand_opening, np.ones((5, 5)))`), independent of image position or case ID.

---

## 5. Certification Verdict

Production parity for V13.3.10 is **CONFIRMED**. The production pipeline incorporates all verified architectural fixes and produces identical results across standalone and integrated execution paths.
