# V13.3.12 — Runtime / VRAM Benchmark and Production Orchestrator Verification

> Case: **PA_04_NoBows_Vest** (frozen definition from `scripts/run_production_acceptance.py`)
> GPU: **NVIDIA GeForce RTX 5050 Laptop, 7.96 GB**
> Harness: [scripts/benchmark_v13_3_12_pa04.py](file:///C:/AI/vsoul-studio/scripts/benchmark_v13_3_12_pa04.py)
> Raw data: [runtime_vram.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_12/runtime_vram.json)

This is **full production execution** through `UniformSwapOrchestrator.run()`,
with fresh 4-step Qwen diffusion — not the cached-candidate compositor-only
transformation suite. Both are reported separately per the handover's
requirement to distinguish them.

---

## 1. Headline result

| Metric | Measured | Target | Verdict |
|---|---|---|---|
| Runtime (mean of 2 fresh runs) | **367.36 s** | < 60 s | ❌ **6.1× over** |
| Runtime spread between runs | 28.17 s | — | — |
| Peak device VRAM | **7.96 / 7.96 GB** | fits 8 GB | ⚠️ **100% of device** |
| Peak torch allocated | 6.85 GB | — | — |
| Peak torch reserved | 7.64 GB | — | — |
| Orchestrator status | `completed` | — | ✅ |
| Validation | `passed=True`, 0 defects | — | ✅ |
| Biometric similarity | 0.9908 | — | ✅ |
| Geometry RMSE | 0.0008 | — | ✅ |

The pipeline **produces a valid, defect-free deliverable** through the real
production path. It is **nowhere near the 60 s performance target**, and it
peaks at the full capacity of the 8 GB device.

---

## 2. Per-run detail

| Run | Total | Pre-diffusion | Diffusion | Post-diffusion | Peak device | Peak alloc | Passed |
|---|---|---|---|---|---|---|---|
| fresh_inference_1 | 353.27 s | 18.02 s | **273.11 s** | 62.14 s | 7.96 GB | 6.851 GB | ✅ |
| fresh_inference_2 | 381.44 s | 8.93 s | **309.46 s** | 63.05 s | 7.96 GB | 6.860 GB | ✅ |

**Diffusion is 77–81% of wall clock.** The 4 Lightning steps run at roughly
47–50 s *per step* (from the progress stage marks), against an 8 GB card where
the transformer is streamed in chunks. Pre-processing (parse, identity
extraction, conditioning) is 9–18 s; all post-diffusion work (compositing,
validation, badge cleanup, finishing, crop) is a stable ~62–63 s.

Implication for optimization: no amount of work on the compositing or
validation stages can reach 60 s, because post-diffusion alone is already
~63 s and diffusion alone is ~290 s. The target requires attacking the
transformer execution strategy itself (residency, quantization, resolution, or
step count), which is the `vsoul-perf` worktree's remit.

---

## 3. Correction to the benchmark method

My first version of this benchmark intended to measure the cached-candidate
path by passing `cached_raw_candidate`, and to report
`fresh − cached` as the diffusion cost. **That subtraction was invalid** and
has been removed. It produced a nonsensical −28.17 s.

Reason: `cache_manager.validate_external_candidate` requires verified
provenance when `diagnostic_mode=False`. In production mode it rejected the
PA_04 debug candidate, and the orchestrator then forced fresh generation
([orchestrator.py:471](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/orchestrator.py#L471)):

```
[CACHE_MANAGER] Production rejected external candidate
[ORCHESTRATOR] Incompatible or unverified explicit raw candidate ... rejected in
production mode. Forcing fresh Qwen generation ...
```

That is **correct, desirable behaviour** — production must not deliver an
output built on an unprovenanced candidate. The consequence is simply that a
cached-vs-fresh subtraction is not measurable through the production entry
point. Run 2 is therefore reported as a second fresh run (a repeatability
replicate), and the diffusion/post split is derived from in-run progress stage
marks instead.

---

## 4. Delivered RGB verification

Deliverable: `outputs/production_acceptance/pa04_v13_3_12/benchmark/bench_fresh_inference_uniform.png`

| Property | Measured | Expected | Verdict |
|---|---|---|---|
| Mode | `RGB` | RGB, no alpha | ✅ |
| Size | 800 × 1024 | configured output resolution | ✅ |
| Channels / dtype | 3 × uint8, range [0, 255] | — | ✅ |
| Corner pixels | (211, 211, 211) ×4 | requested bg (211,211,211) | ✅ exact, deviation 0.0 |
| Near-background fraction | 45.0% | plausible for a portrait | ✅ |
| Pure-black / pure-white px | 6 / 5 | no dead or clipped regions | ✅ |
| Centre-region std | 52.7 | ≫ 0, subject present | ✅ |
| **DPI metadata** | **absent** | 300 DPI | ❌ **see below** |

Both runs produced byte-identical verification statistics, confirming the
post-diffusion path is deterministic given a candidate.

### Pre-existing defect: missing 300 DPI metadata

`CLAUDE.md` specifies the final deliverable is "300 DPI". The `uniform_swap`
orchestrator never passes `dpi=` to `Image.save`, so the delivered PNG carries
no DPI metadata. Only the legacy `qwen_edit_pipeline` sets it
(`dpi=(300, 300)` at qwen_edit_pipeline.py lines 9974, 10157, 16692).

**This is pre-existing, not a regression**: the previously delivered
`outputs/production_acceptance/PA_04_NoBows_Vest_uniform.png` also reports
`dpi=None`.

I have **not** fixed it. It is a one-line change, but it alters what the
production path writes for every case including the six frozen ones, and it was
outside the scope of this benchmark request. Recommend fixing it deliberately
before the frozen-case run.

---

## 5. Reproduction

```bash
# Full production execution, 2 fresh runs, ~12 min total on an RTX 5050
.venv/Scripts/python.exe scripts/benchmark_v13_3_12_pa04.py
```

Delivered-output verification probe: `scratch/verify_delivered.py`.

---

## 6. Status of the handover's Phase 4 items

| Item | Status |
|---|---|
| Execute all ten PA_04 transformation tests | ✅ 9/10 — see [V13_3_12_ROOT_CAUSE_REPORT.md](file:///C:/AI/vsoul-studio/V13_3_12_ROOT_CAUSE_REPORT.md) |
| Export full-resolution visual evidence | ✅ suite sheets + benchmark deliverables |
| Verify final RGB through the production orchestrator | ✅ this report §4 (one pre-existing DPI gap) |
| Measure runtime and peak VRAM | ✅ this report §1–2 — **fails the 60 s target by 6.1×** |
| Mandatory V13.3.12 reports | ✅ all written |
| Independent human visual approval | ⏳ **not issued — stop condition** |
