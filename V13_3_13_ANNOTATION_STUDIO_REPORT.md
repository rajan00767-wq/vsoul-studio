# V13.3.13 — Annotation Studio and Hair-Layer Ablation

## Handover verification

The current [Annotation Studio instructions](tools/annotation_studio/README.md)
cover vertex editing, brush and eraser persistence, and the blank review
session. The validation suite now has 20 tests.

The cached ablation export is reproducible with
`.venv/Scripts/python.exe scripts/export_v13_3_13_hair_provenance.py`.
It reads the four frozen captures and writes to
`outputs/production_acceptance/pa04_v13_3_13/hair_layer_ablation/cached_provenance/`.
Arm A matches the archived Configuration H composite byte for byte. All
four arms have identical saved source and registered candidate RGB. The
package includes 800 × 1024 composites, native-pixel crops, effective layer
alpha masks, and signed per-channel RGB deltas. The intersection measures
shared support of the effective standalone hair and accessory alphas,
including their softened edges. The preserved captures omit the raw input
mask pair and per-arm garment alpha.

In the wedge ROI, the dominant compositor weight among skin-colored pixels
was as follows. The counts use the existing diagnostic skin-color rule.

| Arm | Joint identity | Visible source skin | Garment/background |
|---|---:|---:|---:|
| A, Configuration H | 1,014 | 81 | 124 |
| B, accessories only | 853 | 81 | 124 |
| C, hair only | 1,014 | 81 | 124 |
| D, neither | 0 | 81 | 124 |

Hair alone reproduces the wedge count in A. Accessories alone retain much of
the wedge when hair is disabled. The remaining 205 skin-colored pixels lie
on the visible source-skin and underlying garment/background layers. This
revises the wedge interpretation in the original checkpoint below.

> V13.3.13 §2–§8. **Annotation tool built and working.** Hair-layer ablation
> confirms the dress fragments enter through the **hair layer**, not accessories.
> Tool: [tools/annotation_studio/](file:///C:/AI/vsoul-studio/tools/annotation_studio/)

---

## 1. Startup (Windows)

```powershell
cd C:\AI\vsoul-studio
.venv\Scripts\python.exe -m tools.annotation_studio.server
```

Then open **http://127.0.0.1:8011**

Verified live: `/` 200, `/api/source` returns `no_bows.png 1199×1312`,
`/api/source/image` 200, `/app.js` 200. It loads the **original** PA_04
photograph at native resolution, not the normalized render.

---

## 2. Usage

**Drawing** — pick a class in the sidebar, then:

| Tool | Action |
|---|---|
| Polygon | click vertices, `Enter` to close, `Esc` to cancel |
| Freehand | drag to trace a boundary |
| Brush / Eraser | drag to paint; size slider 2–80 px |
| Hole mode | toggle ON, then draw inside a shape to cut an interior hole |

**Navigation** — wheel to zoom (5%–2400%), `Space`+drag or middle-drag to pan,
**Fit** / **100%** buttons. Zoom is anchored at the cursor.

**Review** — overlay opacity slider, **Show original** toggle, per-class shape
counts in the sidebar.

**History** — `Ctrl+Z` / `Ctrl+Y`, 60 steps.

**Session** — **Save** persists to
`outputs/.../annotations_human/annotation_session.json` and reloads on open.
**Export masks** writes the full package.

### Suggested order for PA_04

1. Zoom to ~400% on the bow. Trace `bow_loops` around each loop, then
   `bow_knot` at the centre, then `ribbon_tails`.
2. Use **Hole mode** for braid visible *through* the bow, or mark it
   `legitimate_gaps` — both subtract from `bow_complete`.
3. Trace `upper_braid` and `lower_braid`, then `original_dress`.
4. Mark anything genuinely undecidable as `ambiguous` rather than forcing it.

---

## 3. Classes and relationships

13 classes. `bow_knot`, `bow_loops`, `ribbon_tails` are **children** of
`bow_complete` (parent = union). `legitimate_gaps` **subtracts** from
`bow_complete`, so braid seen through the bow is never claimed as fabric.

**Overlaps are never silently resolved**: the manifest lists every contested
pixel pair, and the single class-index mask applies a documented priority
(accessory → hair → skin → garment → background → ambiguous).

---

## 4. Independence (§5)

- Loads **only** the original source photograph
- No SCHP, BiSeNet, BiRefNet, legacy or Configuration H mask is displayed or
  used to initialise anything
- `rasterize.py` imports **no** pipeline module — enforced by a test that greps
  the source for pipeline references
- Every export is stamped `PROVISIONAL`; only explicit human action changes it
- Annotations live under `annotations_human/`, read by no inference path

---

## 5. Export format (§6)

Per export: individual binary PNG masks for all 13 classes plus `bow_complete`;
`class_index_mask.png`; `annotation_colour.png`; `annotation_transparent.png`;
`source_with_annotation.png`; native-resolution bow and braid crops;
`polygons.json` (editable); `overlap_contested.png`; and
`annotation_manifest.json` with source dimensions, **source SHA-256**,
annotation version, coordinate mapping, class definitions and approval status.

**Verified round-trip** with a synthetic polygon set:

```
status   : PROVISIONAL
source   : 1199 x 1312   sha256 1cdaab9831141cd9…   (matches frozen PA_04)
bow_loops        21,910   (190×130 rect minus a 60×50 hole ✓)
bow_knot          2,116
legitimate_gaps     656
bow_complete     21,705   (= knot ∪ loops − gaps ✓)
overlaps          2,321   reported, not hidden
```

---

## 6. Validation tests (§7)

`tests/test_annotation_studio.py` — **18 tests, all passing**:

polygon area · interior holes · disconnected shapes · degenerate shapes ignored
· deterministic export · **mask identical regardless of zoom drawn at** ·
sub-pixel round-trip · parent = union of children · gaps subtract from bow ·
all classes rasterize · empty annotation safe · overlaps reported · index
priority · unlabelled = 0 · export round-trip + manifest · mask dimensions ·
default status PROVISIONAL · **no pipeline imports**.

The zoom-independence test is the one that makes the tool trustworthy: it draws
the same shape at 1×, 3.5× and 0.4× with different pans and asserts the masks
are byte-identical.

---

## 7. §8 — hair-layer provenance ablation

Independent of annotation. Arms B/C/D are **diagnostic only**.

| Arm | pink px | pink from source | source contribution | skin in wedge |
|---|---|---|---|---|
| **A** Config H | 7,561 | 5,763 | 331,681 | 1,219 |
| **B** hair disabled | **3,453** | **909** | 211,075 | 1,058 |
| **C** accessories disabled | 7,492 | 5,699 | 331,142 | 1,219 |
| **D** both disabled | 1,557 | **5** | 199,773 | **205** |

**Confirms the diagnosis:**

- Disabling **hair** removes **4,108 px of pink (54.3%)**, and source-derived
  pink collapses **5,763 → 909**.
- Disabling **accessories** changes pink by **69 px (0.9%)** — the accessory
  mask is essentially not the source of the fragments.
- The residual **skin wedge** barely moves for B or C (1,219 → 1,058 → 1,219)
  but drops to **205** when both are off, so it also enters through a
  protected-identity layer rather than the garment render.

So the hair mask carries both the dress fragments **and** most of the skin
wedge. Arm D's 1,557 px of residual pink with only 5 px from source is the
floor: that is the Qwen candidate's own rendering, not contamination.

---

## 8. Status

- Annotation tool: **built, tested, running**. Awaiting human annotation.
- No ground-truth metric is claimed. Bow coverage, accessory precision, recall
  and IoU remain **UNAVAILABLE**.
- No speculative ownership correction was implemented from the rejected
  automated annotations, per §8.
- Production defaults unchanged; `C:/AI/vsoul-perf` untouched; frozen cases
  untouched.

```bash
.venv\Scripts\python.exe -m tools.annotation_studio.server          # port 8011
.venv/Scripts/python.exe _run_tests.py tests.test_annotation_studio # 18 OK
.venv/Scripts/python.exe scripts/run_v13_3_13_hair_layer_ablation.py
```
