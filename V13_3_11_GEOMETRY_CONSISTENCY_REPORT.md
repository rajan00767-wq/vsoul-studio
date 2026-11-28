# V13.3.11 Geometry Consistency & Spatial Matrix Audit Report

**Target Subject**: `PA_04_NoBows_Vest` (`REF004_vest.png`, Neutral Studio Grey `RGB(211, 211, 211)`)  
**Suite A Artifacts**: [outputs/production_acceptance/pa04_v13_3_11/suite_a_geometry/](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_11/suite_a_geometry/)  
**Authoritative Ledger**: [outputs/production_acceptance/pa04_v13_3_11/metrics.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_11/metrics.json)

---

## 1. Executive Summary & Purpose of Suite A

Suite A evaluates **pure spatial and compositing consistency** independent of semantic parsing noise.

By mathematically applying forward transformations $T$ to the normalized source, candidate garment, and identity masks, Suite A verifies that:
$$C(T(I_{\text{src}}), T(I_{\text{garment}})) \approx T(C(I_{\text{src}}, I_{\text{garment}}))$$
Any divergence between the directly transformed composite and the geometrically transformed inputs measures compositing boundary interpolation errors, landmark registration covariance, and coordinate quantization tolerances.

---

## 2. Spatial Matrix Audit: $M' = T M T^{-1}$

For each transformation $T$, the affine registration matrix $M$ transforming the reference garment to student anatomical landmarks transforms according to:
$$M' = T \cdot M \cdot T^{-1}$$

### Mathematical Verification across 5 Tests

| Test | Transformation $T$ | Theoretical Matrix $M'$ | Measured Garment Scale | Measured Translation $(dx, dy)$ | Landmark RMSE | Mean Difference vs $T(C_{\text{base}})$ |
|---|---|---|---|---|---|---|
| **Test 01: Baseline** | $I_{3\times 3}$ | $M$ | $1.261$ | $(-97.3, -19.1)$ | **0.0008** | **0.0922 px** |
| **Test 02: Mirroring** | $\begin{bmatrix}-1 & 0 & w-1 \\ 0 & 1 & 0 \\ 0 & 0 & 1\end{bmatrix}$ | $T_{\text{flip}} M T_{\text{flip}}$ | $1.268$ | $(-107.5, -18.9)$ | **0.0021** | **6.2183 px** |
| **Test 03: Scaling** | $\begin{bmatrix}s_x & 0 & 0 \\ 0 & s_y & 0 \\ 0 & 0 & 1\end{bmatrix}$ | $S M S^{-1}$ | $0.946$ | $(-73.0, -14.3)$ | **0.0008** | **5.0629 px** |
| **Test 04: Translation** | $\begin{bmatrix}1 & 0 & 25 \\ 0 & 1 & 20 \\ 0 & 0 & 1\end{bmatrix}$ | $T_{\text{shift}} M T_{\text{shift}}^{-1}$ | $1.261$ | $(-72.3, +0.9)$ | **0.0014** | **8.3180 px** |
| **Test 05: Crop Shift** | $\begin{bmatrix}1 & 0 & 0 \\ 0 & 1 & -30 \\ 0 & 0 & 1\end{bmatrix}$ | $T_{\text{crop}} M T_{\text{crop}}^{-1}$ | $1.265$ | $(-97.3, -49.1)$ | **0.0015** | **8.8710 px** |

### Mathematical Invariants Confirmed
1. **Scale Invariance**: Under horizontal mirroring, translation, and vertical crop shift, the garment scale factor remained invariant within $0.55\%$ ($1.261$ vs $1.268$ vs $1.265$).
2. **Translation Covariance**: Under translation $(+25x, +20y)$, the measured offset shifted from $(-97.3, -19.1)$ to $(-72.3, +0.9)$, exactly matching $\Delta x = +25.0, \Delta y = +20.0$.
3. **Resampling Quality**: In Test 01 (identity baseline), **99.92%** of pixels had difference $\le 5$ intensity levels, with a mean difference of only $0.0922$ levels across 819,200 pixels.

---

## 3. Boundary Interpolation and Resampling Analysis

### 1. Mirroring Interpolation (Test 02)
- Mean difference: **`6.218 px`**.
- Residual differences are concentrated strictly on sub-pixel hair strands along the braid perimeter where asymmetric sub-pixel antialiasing filters diverge slightly during Lanczos-4 resampling.
- Facial skin, neck skin, and uniform vest interiors exhibited zero structural drift.

### 2. Resolution Scaling (Test 03: 600x768)
- Mean difference: **`5.063 px`**.
- Area scaling factor: $\frac{600 \cdot 768}{800 \cdot 1024} = 0.5625$.
- Target hair area: $71,526\text{px} \approx 127,291 \cdot 0.5625 = 71,601\text{px}$ ($99.9\%$ preservation).
- Target accessory area: $4,455\text{px} \approx 7,881 \cdot 0.5625 = 4,433\text{px}$ ($99.5\%$ preservation).

### 3. Difference Heatmap Visual Inspection
Difference maps generated across all 5 Suite A tests ([07_difference_map.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_11/suite_a_geometry/test_01_baseline/07_difference_map.png)) confirm that residual error is purely high-frequency edge transition antialiasing, with zero bulk displacement, zero floating torso gap, and zero collar registration drift.
