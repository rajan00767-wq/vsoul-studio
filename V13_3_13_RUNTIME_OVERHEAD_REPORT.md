# V13.3.13 — Runtime Overhead Report

> V13.3.13 §11. Consumer-side cost of the V13.3.13 quality-stabilization work,
> measured separately from GPU model inference.
> Harness: [scripts/benchmark_v13_3_13_overhead.py](file:///C:/AI/vsoul-studio/scripts/benchmark_v13_3_13_overhead.py)
> Data: [runtime_overhead.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/runtime_overhead.json)

---

## 1. Headline

| Quantity | Value |
|---|---|
| Per-image consumer overhead | **1.219 s** |
| As % of 367.36 s full production run | **0.33%** |
| As % of 11.65 s segmentation stage | 10.46% |
| Models loaded by the new modules | **0** |
| Additional diffusion passes | **0** |
| Peak VRAM change | **none** (CPU only) |

Measured on real PA_04 masks at production resolution (800×1024), 5 repeats.

---

## 2. Per-component breakdown

| Component | Mean ms | Min | Max |
|---|---|---|---|
| Stage 1 — `build_evidence` | 8.06 | 6.44 | 11.57 |
| Stages 2–5 — full accessory discovery | **1192.04** | 1189.48 | 1196.07 |
| Collar validation (4 sub-metrics) | 18.96 | 18.32 | 20.05 |
| Perturbation suite, 15 transforms *(test only)* | 57.00 | 44.65 | 69.34 |

The perturbation suite is a **test harness** and does not run in production; it
is listed for completeness of the measurement, not as production cost.

---

## 3. Where the cost is, and what it would take to reduce it

**Accessory discovery is 98% of the overhead** (1.192 s of 1.219 s). It is
dominated by two things:

1. Three full-frame LAB distance transforms in `discover_candidates` — one per
   colour reference, each over 800×1024×3 float32.
2. Per-component ring statistics in `classify_components`: each candidate
   component gets its own dilation and boundary median.

Both are straightforwardly reducible if this is ever adopted:

- the LAB distances could be computed once into a stacked array, or restricted
  to the foreground bounding box rather than the full canvas (the subject
  occupies roughly half the frame, so ~2× on that term);
- component ring statistics could be computed on a cropped window per component
  instead of a full-frame dilation, which is where most of the remaining time
  goes.

I have not done either. Optimizing a module that is not yet wired into
production would be premature, and the current cost is already immaterial
against a 367 s runtime.

---

## 4. Against the performance constraints (§11)

| §11 constraint | Status |
|---|---|
| Prefer single-pass existing-model inference | ✅ No model inference added at all |
| Reuse semantic outputs wherever possible | ✅ Modules consume already-computed evidence |
| Measure consumer CPU and GPU overhead separately | ✅ This is pure CPU; GPU unchanged |
| Keep optional model loading isolated | ✅ Nothing optional is loaded; SAM 2 / TTA not used |
| No additional diffusion passes | ✅ Zero |
| Do not modify `C:/AI/vsoul-perf` | ✅ Verified untouched at `26e4535` |

One potential future cost, flagged and **not** incurred: obtaining SCHP's full
per-class probability tensor requires `return_all_classes=True`, which allocates
a 20×1024×800 float32 array (~65 MB) and resizes 20 class planes. The current
implementation uses the `hair_prob` and `clothing_prob` maps SCHP **already
returns**, so this cost is avoided.

---

## 5. Context: this does not help the real performance problem

The 60 s target is missed by **6.1×** (367.36 s measured). That gap is
diffusion, not consumer-side logic:

| Stage | Share of runtime |
|---|---|
| Diffusion (4 Lightning steps) | 273–309 s, **77–81%** |
| Post-diffusion processing | ~63 s |
| Pre-processing incl. segmentation | 9–18 s |
| **V13.3.13 additions** | **1.2 s, 0.33%** |

Nothing in this report moves the performance needle, and nothing in it makes the
problem worse. Closing the 60 s gap requires changing transformer execution,
which is the `vsoul-perf` worktree's remit and explicitly out of scope here.

```bash
.venv/Scripts/python.exe -I scripts/benchmark_v13_3_13_overhead.py   # CPU, seconds
```
