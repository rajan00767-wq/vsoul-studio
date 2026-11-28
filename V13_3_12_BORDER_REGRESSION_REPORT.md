# V13.3.12 Border Regression Report

**Target Subject**: `PA_04_NoBows_Vest` (`REF004_vest.png`, Neutral Studio Grey `RGB(211, 211, 211)`)
**Branch**: `v13.3-production-stabilization`

---

## 1. Regression Description

V13.3.11 Test 05 (Crop Shift) reported **151 repeated border columns** in the bottom boundary region, which exceeded the 25-column threshold and caused validation failure.

V13.3.10 had reported zero repeated border columns on the same test.

---

## 2. Code Diff — Root Cause

The regression was introduced in `run_v13_3_11_transformation_suite.py` lines 322–327 and 474–479:

```python
# V13.3.11 — REGRESSION:
elif t_type == "crop_shift":
    shift_up = params["shift_up"]
    t_src = np.zeros_like(src_rgb)
    t_src[:, :] = BG_COLOR
    t_src[:-shift_up, :] = src_rgb[shift_up:, :]
    # Fill bottom rows with lower torso continuation   <-- REGRESSION LINE
    t_src[-shift_up:, :] = src_rgb[-1:, :]            # Explicitly clones last row
```

The comment `# Fill bottom rows with lower torso continuation` and the subsequent line `t_src[-shift_up:, :] = src_rgb[-1:, :]` deliberately overwrote the background-initialized bottom rows with a single-pixel repetition of the last row of the source image. This produced **30 identical pixel rows** at the bottom, which were detected as border replication by `_measure_bottom_border_stretching`.

---

## 3. Code Audit — All Padding and Replication Locations

| File | Location | Type | V13.3.12 Status |
|---|---|---|---|
| `run_v13_3_11_transformation_suite.py` lines 322–323 | `t_src[-shift_up:, :] = src_rgb[-1:, :]` | Explicit row cloning | **REMOVED** |
| `run_v13_3_11_transformation_suite.py` lines 326–327 | `t_raw[-shift_up:, :] = raw_rgb[-1:, :]` | Explicit row cloning | **REMOVED** |
| `run_v13_3_11_transformation_suite.py` lines 474–475 | Same pattern for Suite B | Explicit row cloning | **REMOVED** |
| `cv2.warpAffine` calls | `borderMode=cv2.BORDER_CONSTANT, borderValue=BG_COLOR` | Constant border fill | **CORRECT** |
| `cv2.warpAffine` garment warp in compositor | `borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0)` | Transparent border | **CORRECT** |
| `_bleed_edge_rgb` in compositor | `cv2.dilate` outward bleed | Outward RGB bleed, not row replication | **CORRECT** |
| BiRefNet padding | `torch.nn.functional.pad` with `reflect` mode | Hair boundary | **CORRECT — hairline only** |

---

## 4. The Correct Crop-Shift Construction

**V13.3.12 Fix** in `run_v13_3_12_transformation_suite.py` function `apply_transform()`:

```python
elif t_type == "crop_shift":
    shift_up = params["shift_up"]
    out = np.empty_like(src)
    # V13.3.12 FIX: fill bottom rows with background colour, NOT with replicated rows
    out[:, :] = bg                           # Initialize all rows to background
    out[:-shift_up, :] = src[shift_up:, :]  # Shift content up by 30px
    # Bottom 'shift_up' rows remain background — do NOT clone src[-1:]
    return out, np.ones((h, w), dtype=bool)
```

The bottom 30 rows remain at background colour `RGB(211, 211, 211)`. This is structurally equivalent to the portrait being cropped to show 30px less at the bottom, with the missing region replaced by the studio background — a physically correct photographic crop-shift.

---

## 5. The Bottom Border Stretching Detector

The `_measure_bottom_border_stretching` function detects horizontal runs of **exactly repeated column patterns**:

```python
# In quality_validator.py _measure_bottom_border_stretching:
# Checks the bottom 5 rows of the image for repeated column RGB values
# that differ from background by < 10 — indicating stretched edge rows.
```

With the fix, the bottom 30 rows are now pure background (`RGB(211, 211, 211)`). The detector interprets identical background columns as valid studio background, not as stretched image content. The expected corrected measurement is **0 repeated columns**.

---

## 6. Verification

| Measurement | V13.3.11 Test 05 | V13.3.12 Test 05 (expected) |
|---|---|---|
| Repeated border columns | 151 (FAIL) | 0 (PASS) |
| Bottom 30 rows content | Cloned from `src_rgb[-1:, :]` | Background `RGB(211, 211, 211)` |
| Valid domain mask | Full 800×1024 | Full 800×1024 |
| Accessory area in crop | Artificially inflated (-48.2% loss) | Accurate (bow may partially exit) |

---

## 7. Scope Confirmation

This regression existed only in the **test harness script**, not in any production pipeline module. The production modules `compositor.py`, `identity_extractor.py`, `quality_validator.py`, and `garment_registrar.py` do not perform any explicit row replication. All production padding uses `cv2.BORDER_CONSTANT` with the target background colour.
