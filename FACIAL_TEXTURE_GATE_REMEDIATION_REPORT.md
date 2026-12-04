# Facial Texture Gate Remediation Report

**Result: the gate is fixed and now returns FAIL on an over-smoothed face. No threshold was changed. The defect was in the test's mock target, not in the detector.**

---

## The failure

`tests/test_v12_4_quality_validation.py::test_v12_4_smoothed_skin_texture_fails_validation` blurs a face region with a 31×31 Gaussian and requires `face_texture_preservation == "FAIL"` plus an `excessive_skin_smoothing` defect. It was returning `PASS`, score `1.0`.

## Investigation

The detector is `pipelines/uniform_swap/quality_validator.py:844-863`. It compares Laplacian variance inside an eroded face mask:

```python
src_var = float(np.var(src_lap[skin_roi]))
cand_var = float(np.var(cand_lap[skin_roi]))
texture_ratio = cand_var / max(1.0, src_var)
if 0.40 <= texture_ratio <= 2.2:   PASS
elif texture_ratio < 0.40:         FAIL + excessive_skin_smoothing
else:                              UNCERTAIN
```

`scratch/_texture_probe.py` computed those values directly on the fixture:

```
face_mask px       : 90000
eroded skin_roi px : 84100
fraction of skin_roi inside the blurred rect : 1.0
src_var            : 2559.8484
cand_var           : 0.6899
texture_ratio      : 0.0003      FAIL requires < 0.40
```

**The ratio is 0.0003 — the arithmetic reaches FAIL by a factor of 1300.** So the detector was never wrong; it was never reached.

The branch is gated on `cand_box is not None` (`:844`), and `cand_box` comes from the face detector at `:699`:

```python
from pipelines.phase2_planner import get_admitted_face_app as _get_insight_app
```

The test patched `pipelines.photo_restoration._get_insight_app` — the **blocked InsightFace** entry point, which production stopped using. Detection therefore failed, `cand_box` stayed `None`, and control fell to the `else` at `:862`, which returns the hardcoded `{"status": "PASS", "score": 1.0, "details": "N/A"}`.

`scratch/_texture_probe2.py`, same fixture, unmodified production code, only the patch target varied:

```
A) pipelines.photo_restoration._get_insight_app   (test)        status PASS  score 1.0   defect False
B) pipelines.phase2_planner.get_admitted_face_app (production)  status FAIL  score 0.0   defect True
```

## Change made

`tests/test_v12_4_quality_validation.py` — six decorators retargeted from `pipelines.photo_restoration._get_insight_app` to `pipelines.phase2_planner.get_admitted_face_app`. Identical change (2 occurrences) in `tests/test_v12_5_passport_framing.py`.

**No production code modified. No threshold lowered.** The brief's prohibition on arbitrarily relaxing a threshold to make a test pass was never in play — the threshold is correct and the measurement supports it by three orders of magnitude.

| | Before | After |
| :--- | ---: | ---: |
| `test_v12_4_quality_validation.py` | 4 failed / 2 passed | **1 failed / 5 passed** |

Now passing: `test_v12_4_smoothed_skin_texture_fails_validation`, `test_v12_4_removed_bindi_fails_validation`, `test_v12_4_mandatory_check_gating`.

Still failing: `test_v12_4_white_buttons_fails_validation` — a separate detector, not texture; left for triage.

---

## Assessment against the stated requirements

| Requirement | Status |
| :--- | :--- |
| Identify excessive smoothing | **Met.** Laplacian-variance ratio < 0.40 → FAIL |
| Preserve genuine skin texture | **Met.** 0.40–2.2 is the PASS band |
| Distinguish natural low-detail from processing-induced loss | **Partial.** The check is a *ratio* against the same source, so a naturally soft photograph yields ≈1.0 and passes. This is the right shape. But see the floor caveat below |
| Account for resolution/resampling | **Not met.** Both images are measured on the same pixel grid; there is no resampling term. The known facial-detail evidence is 690×1025 source vs 420×550 output, which this gate cannot currently compare |
| Avoid SFace similarity as a texture substitute | **Met.** Texture uses Laplacian variance only; `similarity` is a separate check |
| Return REVIEW_REQUIRED rather than PASS when uncertain | **Not met.** The vocabulary is PASS / UNCERTAIN / FAIL, and the no-face-detected branch returns **PASS**, not UNCERTAIN |
| Preserve facial marks, moustache, eyebrows | **Not separately tested.** The gate measures whole-ROI variance; it would not catch loss of a single mole against preserved overall texture |
| No artificial texture, sharpening or restoration models | **Met.** Nothing added |

## Two defects found but deliberately not fixed

**T1 — the fail-open default.** `quality_validator.py:862`: when no face is detected the gate returns `PASS, score 1.0, "N/A"`. A mandatory photographic check should not pass by default when its precondition is unmet; `UNCERTAIN`/`REVIEW_REQUIRED` is the correct outcome and would have made this bug self-announcing. Changing it alters production gate behaviour across every job, so it is proposed, not applied.

**T2 — `max(1.0, src_var)` floors the denominator** (`:853`). For a genuinely low-texture source (`src_var < 1.0`) the ratio is computed against 1.0 rather than the true variance, biasing toward FAIL on already-soft photographs. Not triggered by current fixtures — `src_var` is 2559.8 here — but it is a latent calibration error.

Both are recorded in `PRIORITIZED_REMEDIATION_PLAN.md`.

## On the open facial-smoothing finding

This gate is now demonstrably capable of catching over-smoothing on a controlled fixture. That does **not** close the native-resolution finding from the stabilization audit. The delivered photograph is 420×550 against a 690×1025 source, and this gate has no resampling term — it cannot currently adjudicate that comparison. Calibration against the documented photographic evidence remains outstanding and needs the resolution term first.
