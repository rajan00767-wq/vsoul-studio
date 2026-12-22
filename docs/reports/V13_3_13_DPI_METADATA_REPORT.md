# V13.3.13 — Deliverable DPI Metadata Correction

> Separately documented change, per V13.3.13 spec §9.
> Scope: metadata only. No pixel, geometry or validation behaviour is affected.

---

## 1. Defect

`CLAUDE.md` specifies the final deliverable is `outputs/{job_id}_uniform.png` at
**300 DPI**. The `uniform_swap` orchestrator saved it with a bare
`passport_crop_pil.save(path)` and never passed `dpi=`, so every delivered PNG
carried **no DPI metadata** and printed at the viewer's default density.

Only the legacy `qwen_edit_pipeline` path set it (`dpi=(300, 300)` at
qwen_edit_pipeline.py lines 9974, 10157, 16692).

**Pre-existing, not a V13.3.x regression.** The previously delivered
`outputs/production_acceptance/PA_04_NoBows_Vest_uniform.png` also reports
`dpi=None`.

---

## 2. Change

`pipelines/uniform_swap/orchestrator.py`

- Added module constant `DELIVERABLE_DPI = (300, 300)` with a comment recording
  why it exists.
- The three production-delivery saves inside the `if passed:` branch now pass
  `format="PNG", dpi=DELIVERABLE_DPI`:
  - `{job_id}_uniform.png` (the deliverable)
  - `{job_id}_approved_output.png`
  - `approved_output.png`

Deliberately **not** changed: the ~40 debug/diagnostic image writes, and the
gated `diagnostic_crop.png` written when validation fails. Debug images are
inspection aids, not print assets, and a failed candidate is not a deliverable.

---

## 3. Verification — real production run

Full `UniformSwapOrchestrator.run()` execution, two fresh runs (not synthetic):

| File | DPI | Verdict |
|---|---|---|
| `bench_fresh_inference_1_uniform.png` | (299.9994, 299.9994) | ✅ |
| `bench_fresh_inference_2_uniform.png` | (299.9994, 299.9994) | ✅ |
| `fresh_inference_1_debug/approved_output.png` | (299.9994, 299.9994) | ✅ |
| `fresh_inference_2_debug/approved_output.png` | (299.9994, 299.9994) | ✅ |

PNG stores resolution as integer **pixels per metre**, so 300 DPI round-trips as
299.9994 (300 dpi = 11811.02 px/m, stored as 11811). This is exact-to-format,
not an error; the test asserts closeness within 1.0 DPI rather than equality.

Files in the same directory still reporting `dpi=None`
(`bench_fresh_inference_uniform.png`, `cached_candidate_*`) are **stale
artifacts from the pre-fix benchmark run**, retained as before/after evidence.

Unchanged in the same runs: `status=completed`, `validation_passed=True`, zero
defects, similarity 0.9908, geometry RMSE 0.0008, mode RGB, size 800×1024,
corner background exactly (211, 211, 211).

---

## 4. Regression guard

`tests/test_deliverable_dpi.py` — 3 tests, no model loading, plain `unittest`:

- `DELIVERABLE_DPI` is (300, 300)
- a PNG saved the way the orchestrator saves the deliverable **reads back** at
  300 DPI (asserts the actual round-trip contract, not source text)
- mode and size survive the save

```bash
.venv/Scripts/python.exe _run_tests.py tests.test_deliverable_dpi   # 3 tests OK
```

---

## 5. Runtime impact

None measurable. Writing a PNG `pHYs` chunk is a few bytes of header; it does not
touch the 367 s runtime or the 7.96 GB VRAM peak reported in
[V13_3_12_RUNTIME_VRAM_REPORT.md](file:///C:/AI/vsoul-studio/V13_3_12_RUNTIME_VRAM_REPORT.md).
