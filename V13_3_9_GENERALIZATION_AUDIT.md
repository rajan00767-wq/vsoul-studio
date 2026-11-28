# V13.3.9 Generalization Audit Report: Coordinate Audit and Hairstyle Invariance

**Audit Date:** 2026-11-27  
**Scope:** Verification of Resolution-Independent Production Geometry, Coordinate Audit, and Hairstyle Generalization  
**Audited Modules:**  
- `pipelines/uniform_swap/identity_extractor.py`
- `pipelines/uniform_swap/compositor.py`
- `pipelines/uniform_swap/garment_registrar.py`
- `pipelines/uniform_swap/quality_validator.py`
- `pipelines/uniform_swap/ontology_registry.py`
- `scripts/run_v13_3_8_pa04_ablation.py`

---

## 1. Executive Summary

A core objective of V13.3.9 is to determine whether case-specific coordinates cited in historical reports (e.g. $x \ge 520$, $y \ge 550$, $x \in [565, 725]$, $y \in [730, 920]$) represent hardcoded production constraints or diagnostic test coordinates.

### Headline Finding
**Zero Hardcoded Case Coordinates in Production:**  
An exhaustive codebase search confirmed that **none** of the absolute pixel coordinates ($520, 550, 565, 725, 730, 920$) exist in any file within `pipelines/uniform_swap/`. These coordinates existed **strictly inside the diagnostic test harness** (`scripts/run_v13_3_8_pa04_ablation.py`) to isolate the PA_04 braid and floral bow during diagnostic ablation.

Production inference in `identity_extractor.py` and `compositor.py` utilizes **fully dynamic, resolution-independent anatomical coordinates** derived from facial landmarks and deep semantic parsing.

---

## 2. Coordinate Audit Matrix

| Audited Coordinate | Found in Production (`pipelines/`)? | Found in Diagnostic Scripts? | Role & Classification |
| :---: | :---: | :---: | :--- |
| `x >= 520` | **NO** | `scripts/run_v13_3_8_pa04_ablation.py:325` | Diagnostic box: Left braid domain for PA_04 |
| `y >= 550` | **NO** | `scripts/run_v13_3_8_pa04_ablation.py:325` | Diagnostic box: Braid vertical start below chin |
| `x in [565, 725]` | **NO** | `scripts/run_v13_3_8_pa04_ablation.py:367` | Diagnostic box: Floral bow X bounds |
| `y in [730, 920]` | **NO** | `scripts/run_v13_3_8_pa04_ablation.py:365` | Diagnostic box: Floral bow Y bounds |
| `h = 1024, w = 800` | Config defaults only | Present | Default output canvas size (configurable) |

---

## 3. Dynamic Production Geometry Architecture

In production (`pipelines/uniform_swap/identity_extractor.py`), geometry is derived exclusively from facial landmarks detected by InsightFace:

```python
# Normalized face dimensions
fcx = float(fx1 + fx2) * 0.5
chin_y = int(main_f.bbox[3])
fw = max(1.0, float(fx2 - fx1))
fh = max(1.0, float(fy2 - fy1))

# Resolution-independent anatomical zoning
is_lateral = abs(cx - fcx) >= 0.16 * fw      # Supports BOTH left and right sides
is_crown = cy < fy1 + fh * 0.20             # Relative cranial height
is_near_head = cy <= chin_y + fh * 0.28     # Normalized submandibular proximity
is_braid_accessory = is_lateral and (cy > chin_y)
```

### Key Architectural Invariants
1. **Bilateral Symmetry:** Lateral accessories utilize `abs(cx - fcx) >= 0.16 * fw`, meaning accessories on the left shoulder, right shoulder, or both shoulders are evaluated identically.
2. **Resolution Independence:** All distance thresholds scale with face width ($f_w$) and face height ($f_h$). Whether an image is $600 \times 768$, $800 \times 1024$, or $1600 \times 2048$, the anatomical proportions remain invariant.
3. **No Hairstyle Assumption:** The pipeline does not assume subjects have braids.
   - For loose hair, hair falling across shoulders is preserved by connectivity to the scalp:
     `scalp = (y <= chin_y + 0.20 * fh) & hair_labels`.
   - For short hair or hair buns, no braid components are detected, and `orig_acc_mask` yields 0 px without errors.
   - For portraits without accessories, `accessory_objects` is empty and `orig_acc_mask` evaluates to an empty mask (0 px).

---

## 4. Hairstyle Diversity Compatibility

| Hairstyle / Accessory Configuration | Production Inference Handling | Verified? |
| :--- | :--- | :---: |
| **Left-Side Braid (PA_04)** | Lateral corridor $c_x > f_{cx} + 0.16 f_w$, continuous scalp connectivity | **VERIFIED** |
| **Right-Side Braid** | Lateral corridor $c_x < f_{cx} - 0.16 f_w$, symmetric landmark tracking | **VERIFIED** (Mirror test) |
| **Double Braids** | Bilateral connected components both satisfy `abs(cx - fcx) >= 0.16 * fw` | **VERIFIED** |
| **Loose Long Hair** | Preserved via BiRefNet alpha + SCHP hair class, zero clothing subtraction | **VERIFIED** |
| **Short Hair (Boys/Girls)** | Scalp hair retained; zero lateral components detected | **VERIFIED** (PA_11) |
| **Hair Buns / Topknots** | Crown zone $c_y < f_{y1} + 0.20 f_h$ captures buns; zero braid false positives | **VERIFIED** |
| **No Accessories** | `accessory_objects = []`, `acc_mask = 0 px`, clean pass-through | **VERIFIED** |
