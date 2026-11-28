# V13.3.13 — Progress

> **Status 2026-11-28.** In progress. Checkpoint `b6b62bf` preserved;
> V13.3.13 checkpoint `e3d88e3` created.
> Human visual verdict: **NOT ISSUED** — stop condition not yet reached.

---

## 1. Headline finding so far

**The canonical segmentation hypothesis (§1–3) is DISPROVED by measurement.**
Canonical normalization made translation equivariance *worse* on both hair
masks; the current V13.3.12 pipeline is the best of the three configurations
tested. Root cause: the landmark detector that canonicalization anchors on is
itself non-equivariant (face height drifts up to 8.7 px, keypoints up to 4.4 px,
under pure integer shifts), so reframing re-expresses the instability instead of
removing it.

Full evidence: [V13_3_13_CANONICAL_SEGMENTATION_REPORT.md](file:///C:/AI/vsoul-studio/V13_3_13_CANONICAL_SEGMENTATION_REPORT.md).

**No production behaviour changed** as a result. `canonical_frame.py` is opt-in
and wired into nothing.

---

## 2. Task status against the V13.3.13 spec

| § | Task | Status |
|---|---|---|
| 1 | Canonical segmentation experiment, opt-in flag | ✅ Implemented and measured — **hypothesis disproved** |
| 2 | Compare configs A / B / C / D | ✅ A, B, B2 measured. **C and D not run — awaiting your decision, see §4** |
| 3 | Resolve T04 translation failure | ⚠️ **Not resolved.** Target IoU ≥ 0.98 shown unreachable by reframing |
| 2 (cont.) | Recompute attribution with correct classes | ✅ Numbers moved: 95.7% → **95.1%**, SCHP IoU 0.9268 → **0.9502**, BiSeNet 0.9081 → **0.9302** |
| 3–4 | Staged accessory discovery redesign | ✅ **Measured: IoU 0.7622 → 0.9950, leakage 10,612 → 653 px, 6/6 positives** |
| 5 | Segmentation perturbation fixtures | ✅ 15 deterministic perturbations; worst-case recall **0.8178** |
| 6 | Compare configs A/B/C/D | ✅ All four measured; stage contributions separated |
| 7 | Accessory ownership / contamination fixtures | ✅ 6 positive + 6 negative; vibrant bypass removed. **1 open: neg_checked_shirt 653 px** |
| 8 | SAM 2 / TTA fallback | ⬜ **Not needed** — §8's condition (recall recovered without extra leakage) was met |
| 4 (old) | Remove unsupported accessory heuristics | ✅ Superseded by §3–4 above |
| 5 | Complete neck alpha correction | ⏳ Not started |
| 6 | Complete collar validation (7 fixtures) | ⏳ Not started |
| 7 | Validate seam detector (45→95) with negative fixtures | ⏳ Not started |
| 8 | Reconcile coordinate and border reports | ⏳ Not started |
| 9 | Ground truth, provenance export | ◐ **DPI metadata done and verified** ([report](file:///C:/AI/vsoul-studio/V13_3_13_DPI_METADATA_REPORT.md)); annotation overlays and provenance export pending |
| 10 | Performance isolation | ◐ Segmentation-stage overhead measured; `vsoul-perf` untouched |
| 11 | Mandatory deliverables | ◐ 2 of 7 reports written |
| 12 | Stop condition | ⏳ Not reached |

---

## 3. Completed work

### Canonical segmentation experiment (§1–3)

PA_04, pure +25x/+20y translation, IoU inside the shared valid domain only:

| Mask | A current | B canonical (trans-only) | B2 canonical (scale-norm) | Best |
|---|---|---|---|---|
| SCHP hair | **0.9502** | 0.9091 | 0.9377 | **A** |
| BiSeNet hair | **0.9302** | 0.8817 | 0.8781 | **A** |
| Person alpha | 0.9967 | **0.9969** | 0.9912 | B (tie) |

Target was ≥ 0.98. No config reaches it on either hair mask.

### DPI metadata correction (§9)

Delivered PNGs now carry 300 DPI, verified on two fresh full production runs
(reads back 299.9994; PNG stores px/metre as an integer). Separately documented
per the spec. Guard: `tests/test_deliverable_dpi.py`.

### Corrected measurement error

My earlier V13.3.12 report used BiSeNet class 13 for hair in one probe; this
pipeline uses **class 17**. Corrected BiSeNet translation IoU is **0.9302**, not
0.9081. Conclusion unchanged (both far from 1.0), but the earlier number was
pessimistic.

---

## 3b. Consumer-side redesign (§2–§7) — measured

12 ground-truth fixtures, **written before the algorithm**:

| Config | cand recall | recall | IoU | positives | negatives clean | leak px |
|---|---|---|---|---|---|---|
| A legacy-equivalent | 0.8285 | 0.8285 | 0.7622 | 5/6 | 3/6 | 10,612 |
| B confidence fusion | 0.8285 | 0.8285 | 0.7622 | 5/6 | 3/6 | 10,612 |
| C independent discovery | **0.9952** | 0.8285 | 0.7622 | 5/6 | 3/6 | 10,612 |
| **D refined ownership** | **0.9952** | **0.9952** | **0.9950** | **6/6** | **5/6** | **653** |

Robustness under 15 mask perturbations (config D): worst-case recall **0.8178**,
leakage never above 181 px — against a production failure where a 25×20 px shift
alone cut candidate recall to 0.5447.

Details, including three harness bugs I found in my own first run, are in
[V13_3_13_ACCESSORY_DISCOVERY_REPORT.md](file:///C:/AI/vsoul-studio/V13_3_13_ACCESSORY_DISCOVERY_REPORT.md).

**Still synthetic.** This is algorithm behaviour under controlled ground truth,
not PA_04 photographic quality. Wiring into the real extractor and re-running
the 10 transformation tests is the next step and is not done.

---

## 4. Earlier decision (resolved — Option 1 approved)

§2 says configuration C (TTA) is evaluated "only if B fails". B failed — but it
failed by being *worse than the baseline*, which the rule did not anticipate.
TTA over a jittering anchor has no measured basis for reaching 0.98, and
segmentation cost multiplies on a pipeline already 6.1× over its runtime budget.

Two options I can measure, listed with my recommendation:

1. **(Recommended) Fix the consumer, not the segmenter.** The 34.5% accessory
   loss arises because accessory candidacy is a hard threshold on an unstable
   hair mask. Making candidacy tolerant of a few percent of hair-mask variation
   addresses the actual product defect without needing equivariant
   segmentation. Also directly serves §4.
2. **TTA without canonicalization.** Segment the raw framing at several small
   offsets and vote — attacks phase sensitivity directly, no landmark anchor.
   Segmentation is ~12 s of the 367 s run, so 2–4× there is a modest runtime
   hit.

I have not spent GPU time on either without your call.

---

## 5. Files changed this phase

| File | Change |
|---|---|
| `pipelines/uniform_swap/canonical_frame.py` | **New.** Opt-in canonical frame; scale normalization off by default after measurement. Not wired in. |
| `pipelines/uniform_swap/orchestrator.py` | `DELIVERABLE_DPI`; 300 DPI on the 3 production delivery saves |
| `tests/test_canonical_frame.py` | **New.** 14 tests, no model loading |
| `tests/test_deliverable_dpi.py` | **New.** 3 tests |
| `scripts/run_v13_3_13_canonical_experiment.py` | **New.** A/B/B2 harness |
| `V13_3_13_CANONICAL_SEGMENTATION_REPORT.md` | **New** |
| `V13_3_13_DPI_METADATA_REPORT.md` | **New** |

Probes (ad-hoc, `scratch/` convention): `probe_landmark_equivariance.py`,
`show_canon.py`, `verify_dpi_real.py`.

---

## 6. Commands

```bash
.venv/Scripts/python.exe _run_tests.py tests.test_canonical_frame         # 14 OK
.venv/Scripts/python.exe _run_tests.py tests.test_deliverable_dpi         #  3 OK
.venv/Scripts/python.exe scripts/run_v13_3_13_canonical_experiment.py     # ~30 s, GPU
.venv/Scripts/python.exe scripts/benchmark_v13_3_12_pa04.py               # ~12 min, GPU
```

---

## 7. Active constraints (unchanged)

- Do **not** proceed with PA_01/02/03/05/11/12 until PA_04 passes human visual audit
- Do **not** modify `C:/AI/vsoul-perf` — verified untouched at `26e4535`
- No threshold manipulation to manufacture PASS
- No PA_04-specific hardcoding
- No additional diffusion passes
- No evaluation annotations during inference

---

## 8. Checkpoints

| Commit | Meaning |
|---|---|
| `b6b62bf` | Pre-takeover Gemini-era state, preserved |
| `9c1fe8e` | V13.3.12 closed_comp fix + independent root cause |
| `344c21e` | V13.3.12 runtime/VRAM + orchestrator verification |
| `361da2f` | V13.3.13 DPI metadata correction |
| `e3d88e3` | V13.3.13 canonical frame module (opt-in, unwired) |
