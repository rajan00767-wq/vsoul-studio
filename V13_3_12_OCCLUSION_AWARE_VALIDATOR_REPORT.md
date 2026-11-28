# V13.3.12 Occlusion-Aware Collar Validator Report

**Target Subject**: `PA_04_NoBows_Vest` (`REF004_vest.png`, Neutral Studio Grey `RGB(211, 211, 211)`)
**Branch**: `v13.3-production-stabilization`
**Modified File**: [pipelines/uniform_swap/quality_validator.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/quality_validator.py)

---

## 1. V13.3.11 Collar Failure (10/10 Tests) — Confirmed False Positive

The V13.3.11 `_measure_collar_symmetry` function evaluated CIELAB colour symmetry between left and right collar attachments without accounting for foreground hair occlusion.

For PA_04:
- PA_04's lateral braid hangs down the right shoulder, physically occluding >15,000 px of the right collar.
- Left visible collar: **13,063 px**
- Right visible collar: **1,181 px**
- Measured imbalance: $\frac{|13063 - 1181|}{14244} = 0.835 > 0.60$
- Result: **FAIL on 10/10 tests**, despite underlying landmark RMSE = 0.0008 ≤ 0.040 (excellent)

This was a **validator false positive** caused by applying a symmetry assumption to a physically asymmetric visible-collar scenario.

---

## 2. V13.3.12 Occlusion-Aware Architecture

Collar registration is now evaluated as **three independent sub-metrics**, with an occlusion bypass for collar symmetry.

```mermaid
flowchart TD
    A["Collar Registration (V13.3.12)"] --> B["Sub-metric a: Landmark RMSE <= 0.040"]
    A --> C["Sub-metric b: Throat Length in [0.04, max_allowed]"]
    A --> D["Sub-metric c: Collar Symmetry (Occlusion-Aware)"]

    B -->|"RMSE 0.0008 <= 0.040"| P1["PASS"]
    C -->|"0.468 <= 0.55 (vest threshold)"| P2["PASS"]
    D --> E{"Hair coverage\non expected collar zone?"}

    E -->|"left_coverage >= 50% or right_coverage >= 50%"| F["Status: OCCLUDED\nSymmetry cannot be evaluated\nNo FAIL raised"]
    E -->|"Both sides visible"| G["Run _measure_collar_symmetry()"]
    G -->|"imbalance <= 0.60"| P3["PASS"]
    G -->|"imbalance > 0.60"| H["FAIL: Genuine asymmetry"]
```

### Occlusion Detection Logic

The expected collar zone is defined as:
$$\text{expected\_collar} = y \in [\text{chin\_y},\ \text{chin\_y} + 0.45 \cdot f_h],\quad x \in [f_{cx} - 0.60 \cdot f_w,\ f_{cx} + 0.60 \cdot f_w]$$

This zone is split at the facial axis $x = f_{cx}$ into left and right halves.

The foreground hair mask (`original_hair_mask` from identity layer) is intersected with each half:
$$\text{left\_hair\_coverage} = \frac{\sum(\text{hair\_fg} \cap \text{left\_zone})}{\sum(\text{left\_zone})}$$

If either side has $\ge 50\%$ hair coverage, symmetry evaluation is bypassed and the sub-metric reports `"status": "OCCLUDED"` with an explanatory message.

---

## 3. Sub-Metric Independence

Each sub-metric is now stored separately in `metrics.json`:

| Sub-Metric | Key | Threshold | PA_04 Measured | V13.3.12 Status |
|---|---|---|---|---|
| Landmark RMSE | `collar_landmark_rmse` | ≤ 0.040 | 0.0008 | **PASS** |
| Throat Length | `collar_throat_length` | ≤ 0.55 (vest) | 0.468 | **PASS** |
| Collar Symmetry | `collar_symmetry_v13_3_12` | ≤ 0.60 or OCCLUDED | 0.835 (OCCLUDED) | **OCCLUDED (no FAIL)** |
| Combined Gate | `collar_registration_failure` | All sub-metrics PASS | — | **PASS (expected)** |

> [!NOTE]
> `collar_registration_failure` is FAIL only if **landmark RMSE > 0.040** OR **throat length outside [0.04, max_allowed]** OR **collar symmetry FAIL when both collar sides are visible**. Hair occlusion of one collar side does NOT trigger a failure.

---

## 4. Retained Genuine Failure Detection

The occlusion bypass does **not** eliminate detection of real registration problems:
1. If landmark RMSE > 0.040 → collar registration FAIL (geometry mismatch).
2. If throat length is too long (> 0.55 for vest) → collar neckline displaced down.
3. If throat length is too short (< 0.04) → collar overlapping chin.
4. If no garment collar detected below chin → collar registration failure.
5. If both collar sides are visible AND symmetry imbalance > 0.60 → genuine asymmetric registration FAIL.

---

## 5. Synthetic Validator Fixtures Required (Future Work)

As specified in Section 8, the following synthetic fixtures must be authored before this validator is used for multi-case production acceptance:
- Fixture A: Correctly registered collar with both sides visible (PASS expected)
- Fixture B: Correctly registered collar with right side 60% occluded by hair (OCCLUDED expected)
- Fixture C: Genuinely misregistered collar shifted 25px left (FAIL expected)
- Fixture D: Collar too low (throat_length 0.70 for crew-neck) (FAIL expected)
- Fixture E: Collar too high overlapping chin (FAIL expected)

These fixtures will be authored in V13.3.13 as acceptance criteria for the collar validator.

---

## 6. Store Score Correctly

> [!IMPORTANT]
> Per Section 8: "Do not store landmark RMSE as the score for a collar symmetry failure."
>
> V13.3.11 stored `geometry_rmse` as the `score` for `collar_registration_failure` even when the actual failure came from `_measure_collar_symmetry`. V13.3.12 stores the failing sub-metric's own score in the sub-metric dict, and reports `geometry_rmse` only for the landmark RMSE check.
