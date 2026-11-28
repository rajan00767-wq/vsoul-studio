# V13.3.13 — Candidate Partitioning Report

> V13.3.13 §4–§5. Object-level partitioning + a corrected lattice cue
> **recover the genuine PA_04 floral bow**: 316 px → **21,624 px** in the bow
> region, against a legacy baseline of 13,594 px.
> **Not production-ready** — it now over-captures adjacent dress. §5 below.
> Module: [candidate_partitioning.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/candidate_partitioning.py) — **experimental, off by default**
> Data: [partitioning_results.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/partitioning/partitioning_results.json)

---

## 1. §3 — pixel accounting, and the discrepancy explained

You were right to challenge the arithmetic. Both figures were correct and
measured different things. All set identities verified exactly:

| Quantity | Whole frame | Bow ROI |
|---|---|---|
| Legacy area | 15,841 | 13,594 |
| Experimental area | 5,929 | 316 |
| **Intersection** | **146** | 82 |
| Legacy-only (removed) | 15,695 | **13,512** |
| Experimental-only (added) | 5,783 | 234 |
| Symmetric difference | 21,478 | 13,746 |
| **Net difference** | 9,912 | **13,278** |

- `intersection + legacy_only = legacy_area` ✅
- `intersection + experimental_only = experimental_area` ✅
- `legacy_only − experimental_only = net_difference` ✅

**The 13,512 vs 13,278 gap is exactly the 234 experimental-only pixels** Config E
added in the ROI. "Removed" is the legacy-only set; "net reduction" nets off
what was added.

A worse fact surfaced in the same accounting: **whole-frame intersection is only
146 px.** The two masks are essentially disjoint — Config E did not refine the
legacy mask, it produced something unrelated.

---

## 2. §13 — the code responsible for zero garment overlap

Traced by instrumenting each stage rather than inferring from statistics:

| Stage | Output px | Inside semantic garment |
|---|---|---|
| `discover_candidates` | 71,036 | **46,638** |
| `classify_components` (accepted union) | 5,940 | **0** |
| `refine_boundaries` | 5,929 | 0 |

`refine_boundaries` stripped **zero** garment pixels. **The veto lives in stage 3,
`classify_components`** — 46,638 garment-labelled candidates enter ownership and
not one survives, across 13 accepted components. Named, not inferred.

---

## 3. §4 — approach and why watershed first

**Edge-aware watershed**, chosen as the simplest viable option:

- no new dependency, no extra model, no segmentation re-run
- one vectorised OpenCV call on the component's bounding box only
- directly encodes what separates a bow from the dress beneath it — a ridge of
  locally strong LAB gradient
- **does not require a closed boundary**: it floods from interior seeds and
  meets at ridges, so an outline interrupted by overlapping hair or low
  contrast still separates

Superpixels would oversegment without regard to boundary strength; graph-cut
needs seeds we do not reliably have; RAG merging is a post-step addable later.
Per the directive, alternatives are benchmarked only if this fails. It did not.

Gradients are computed in **LAB**, taking the max across channels: a floral bow
on a floral dress shares a palette, and the boundary survives in chroma where
luminance barely changes.

Safety properties: a component with no significant internal ridge structure is
returned **unchanged**, so partitioning can only refine, never merge. Leftover
fragments and watershed ridge lines are reassigned to their nearest kept
subregion, so **no candidate pixel is silently dropped**.

---

## 4. The result — and the second bug it exposed

Partitioning alone changed nothing (bow still 316 px). The partition itself
worked — it split the 42,454 px blob and produced a **14,338 px subregion with
13,027 px inside the bow ROI, median RGB [186, 125, 152]**, which is the floral
bow. But that subregion scored **+1.039, "uncertain"**, just under the 1.2
accept threshold:

```
area=14,338  roi=13,027  score=+1.039  UNCERTAIN  rgb=(186,125,152)
  touches_hair       +1.000      garment_continuity  -0.342
  inside_hair_band   +0.300      lattice_membership  -1.000   <-- decisive
  rgb_boundary       +0.700      deep_in_garment     -0.072
```

**`lattice_membership` was measuring the dress and charging the bow for it.**
The cue tested only whether a region *sits at* a lattice phase — and a bow lying
on a patterned dress does, by coincidence.

Fixed at the cue, not the threshold: a region is part of the garment's pattern
only if **its own interior repeats at the garment's period**. Position on a
lattice is not membership of it.

| Config | accessory px | bow ROI px | recovery vs legacy | garment overlap |
|---|---|---|---|---|
| E component-level | 6,517 | 316 | 0.023 | 0 |
| **F partitioned** | 33,695 | **21,624** | **1.591** | 21,597 |

Visual confirmation: `crop_bow_F_partitioned.png` shows the **complete floral
bow**, better formed than the legacy mask's version.

Partitioning statistics: 243 input components → 68 subregions, 3 components
split, 71,036 px in → 67,909 px out.

---

## 5. Honest status — this is not a fix yet

**Recovery is 1.591×, which is over-capture, not success.** Config F now pulls in
21,597 px overlapping the garment. Some of that is genuine bow that SCHP labels
clothing; some is certainly adjacent dress. **Without approved ground truth I
cannot say which, and I will not claim the ratio is correct.**

What is established:

- ✅ The merged-component diagnosis was right, and partitioning addresses it
- ✅ The bow is recoverable — it is no longer destroyed
- ✅ Fixtures hold: 11/11 positives, recall 0.9966, IoU 0.9880, unchanged
- ❌ `neg_checked_garment` still leaks 870 px (10/11 negatives clean)
- ❌ Over-capture of adjacent dress is unquantified pending annotation
- ❌ Only 3 of 243 components split — most are already object-scale, but this
  needs checking against more subjects

Per §11, leakage is reported separately from fixture-level clean classification,
and no threshold was moved to meet a target.

---

## 6. §12 — cost

| | value |
|---|---|
| Partitioning runtime | **~0.78 s** (F 3.65 s vs E 2.87 s total) |
| Target | < 500 ms |
| Extra models / segmentation / diffusion | **none** |
| GPU memory change | none — CPU only |

**Over the 500 ms target.** The cost is the LAB gradient computed once per frame
plus per-component watershed. Reducible by restricting the gradient to candidate
bounding boxes rather than the full frame, which is not yet done.

---

## 7. Status

Experimental, `enable_partitioning=False` by default, wired into nothing that
runs in production. Production default remains legacy extraction.

All PA_04 accessory metrics remain **UNAVAILABLE** pending approved annotation.

```bash
.venv/Scripts/python.exe scripts/run_v13_3_13_partitioning.py        # GPU, ~3 min
.venv/Scripts/python.exe -I scripts/audit_v13_3_13_pixel_accounting.py
```
