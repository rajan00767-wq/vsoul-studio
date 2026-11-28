# V13.3.13 — Collar Validator Report

> V13.3.13 §6. **12/12 fixtures pass; PA_04 collar validation PASSES**
> (completeness 0.7357). Original skin interrupting the collar is down to
> **83 px**.
> Two measurement errors of mine were found and corrected on the way, both of
> which had produced false failures.
> Evidence: [collar/](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/collar/)

---

## 1. Fixtures (§6)

```
12 tests, 0 failures, 0 errors -> all_passed = True
```

All seven required cases plus five availability-semantics tests: correct collar,
partial braid occlusion, complete occlusion (reported unavailable), missing
collar, misregistration, collar over chin, incorrect V-neck geometry.

---

## 2. The separation §6 requires

Authentic source ownership and target garment visibility are now distinct:

```
expected_visible_collar = registered_collar AND NOT legitimate_occluder

legitimate_occluder   = genuine hair/braid ∪ genuine accessories
illegitimate (never)  = original chest skin, original dress fragments
```

Target geometry comes from the **registered candidate**, not from the source:
the candidate is parsed, its clothing classes extracted, and the result warped
into source coordinates by the garment registrar's own matrix.

---

## 3. PA_04 result

| Measurement | Value |
|---|---|
| Registered collar | 147,493 px |
| Legitimate occlusion (braid + bow) | 35,248 px |
| **Expected visible** | **112,245 px** |
| **Observed visible** | **83,808 px** |
| **Visible completeness** | **0.7357** |
| Interrupted | 29,668 px |
| **Interrupted by original skin** | **83 px** |
| Interrupted by original dress | 1,555 px |

| Validator sub-metric | Status | Score |
|---|---|---|
| visible_completeness | **MEASURED** | 0.7357 |
| boundary_alignment | **MEASURED** | 0.0162 |
| apex_alignment | UNAVAILABLE | — |
| anchor_residual | UNAVAILABLE | — |
| **Overall** | **PASSED** | — |

**No blanket vest exemption** was used. Unavailable sub-metrics are reported as
unavailable, never as passes.

**Visual confirmation**: `crop_collar_visibility.png` shows both collar sides
and the V-neck apex in green (correctly rendered), with the braid and bow
legitimately occluding. Remaining red is the shoulder/background edge at the
band boundary, not a collar defect.

---

## 4. Two measurement errors I made

Both produced **false failures**, and both were caught by looking at the
overlay rather than the number.

### 4.1 The collar band was the whole torso

My first band took the registered garment across the **full frame width**:
245,759 px — the entire shirt and vest. Worse, it counted the subject's **neck**
as "interrupted collar", when neck skin there is correct and is not the collar
failing to render.

Reported completeness: **0.4792**. Entirely a harness artifact.

Corrected: the collar is garment immediately around the neck opening — within
±1.15 face widths of the face centre, 0.60 face heights below the chin, with
authentic head/neck excluded outright.

### 4.2 The observation test was wrong

I tested "is this pixel closer to the raw candidate than to the source"
(`d_raw < d_src`). The compositor **tone-finishes** the candidate, so
correctly-rendered collar fabric is not numerically closest to the raw
candidate, and the real collar was reported interrupted.

Reported completeness after the band fix but before this one: **0.6156**.

Corrected: parse the **composite itself** and test semantic identity — a pixel
counts as observed collar when the composite renders clothing there and has not
retained original source content.

Progression: 0.4792 → 0.6156 → **0.7357**, all from fixing measurement, with no
change to the pipeline.

---

## 5. §2–§3 corrections, carried here for completeness

| Question | Answer |
|---|---|
| Why 0.9948 not 0.995? | **uint8 output quantization.** Float solver reaches 0.9950 in every case; max loss 0.0028. Target not relaxed. |
| Does k ≤ 64 always bracket? | A single layer below α ≈ 0.0155 cannot reach 0.995. Such pixels are **left as-is** — opacity is never manufactured in genuine gaps. |
| Why did "already opaque" move 0.9900 → 0.9882? | **My harness**, not the function: `0.99 × 255 = 252.45 → 252 = 0.98824`. Seam not detected; pixel untouched. |
| Byte-identical outside the domain? | **Verified**: 0 of 3,647 changed pixels were already-opaque. |
| Ratio preservation claim | **Corrected**: a shared scale preserves ratios only **before clipping**; once an alpha saturates, exact preservation no longer holds. |

---

## 6. Open

- **Completeness 0.7357** is a pass but not perfect. The 29,668 interrupted px
  are dominated by band-edge effects at the shoulder, not by old content
  (skin 83 px, dress 1,555 px).
- `apex_alignment` and `anchor_residual` remain **UNAVAILABLE** — the opening
  and landmark inputs are not yet wired from the registrar.
- Thresholds remain **experimental**, validated on synthetic geometry and now
  one real case.

Still outstanding (§8): detached fragment, 870 px checked leak, source-adaptive
skin, annotations, braid topology, translation root cause, crop-shift, seam.

```bash
.venv/Scripts/python.exe scripts/run_v13_3_13_collar_verification.py   # GPU
.venv/Scripts/python.exe -I scripts/verify_v13_3_13_alpha_quantization.py
```
