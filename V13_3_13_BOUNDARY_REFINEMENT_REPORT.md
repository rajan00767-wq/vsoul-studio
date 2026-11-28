# V13.3.13 — Boundary Refinement Report

> V13.3.13 §5–§6, §12. Local refinement reduces over-capture **1.591× → 1.394×**
> while keeping the bow intact, and resolves the §12 runtime concern.
> Module: [ownership_boundary_refinement.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/ownership_boundary_refinement.py) — **experimental, off by default**
> Data: [refinement_results.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/refinement/refinement_results.json)

---

## 1. Result

Real PA_04, legacy bow-ROI baseline 13,594 px:

| Config | accessory px | bow ROI px | recovery | garment overlap | hair-attached |
|---|---|---|---|---|---|
| F partitioned | 33,695 | 21,624 | 1.591 | 21,597 | 22,703 |
| **G refined** | **30,323** | **18,956** | **1.394** | **18,225** | 22,703 |

Refinement diagnostics: 8 regions processed, 21,004 px contested, **3,372 px
reassigned to garment**, 174 px flagged uncertain.

Fixtures improved rather than regressed:

| | F | **G** |
|---|---|---|
| positive mean recall | 0.9966 | **0.9966** |
| positive mean IoU | 0.9880 | **0.9909** |
| positives found | 11/11 | **11/11** |
| negatives clean | 10/11 | **10/11** |
| total leakage | 1,178 px | **1,064 px** |

Visual check (`crop_bow_G_refined.png`): the bow remains complete and
well-formed. Refinement removed boundary pixels, not bow structure.

---

## 2. Approach, and why this one

**Edge-aware local reassignment, seeded from confident interiors.**

Chosen over local graph-cut because it needs no new dependency, runs only on the
contested band, and reuses the same LAB-gradient boundary evidence partitioning
already computes — so there is no second, inconsistent notion of "edge". Per the
directive, only the simplest effective approach is implemented; graph-cut
remains the documented fallback.

Per accepted region:

1. **Contested band** — accepted pixels that are *also* semantically garment and
   within 18 px of the region boundary. Interior beyond that is never touched.
2. **Seeds** — accessory seed from accepted interior with hair attachment or no
   garment label; garment seed from nearby garment *outside* the region.
3. **Propagation** — weighted distance transforms where strong LAB edges raise
   the step cost, so a class does not propagate across a real boundary.
4. **Assignment** — nearer class wins; near-ties are marked **uncertain** rather
   than guessed.

### Constraints honoured (§5–§6)

| Constraint | How |
|---|---|
| Only contested boundaries processed | 18 px band, garment-labelled only |
| No global erosion | Interior never enters the band |
| No new accessory pixels generated | Refinement can only *remove* from what the region already holds |
| Fine ribbon edges preserved | Hair-attached contested pixels are kept even when semantically garment |
| Uncertain reported, not guessed | 174 px flagged |
| Legacy not treated as ground truth | Target is boundary evidence, not legacy area |
| No PA_04-specific rules | No colours, coordinates or side assumptions |

---

## 3. §12 — runtime, and a correction to my earlier figure

Median and p95 over 5 repeats on the real 800×1024 frame:

| Stage | median | p95 | target |
|---|---|---|---|
| **Partitioning** | **365.2 ms** | 373.4 ms | 500 ms ✅ |
| **Refinement** | **63.7 ms** | 66.6 ms | 500 ms ✅ |
| Combined | ~429 ms | ~440 ms | 500 ms ✅ |

**My earlier "≈780 ms, over target" figure was wrong.** It was a difference of
two end-to-end `run()` calls, so it included discovery and ownership, not the
partitioning function. Measured directly, partitioning is **365 ms — inside the
500 ms target**, and the optimisations I proposed (restricting gradients to
contested boxes) are not currently needed.

No extra models, no segmentation re-run, no diffusion passes, CPU only, no GPU
memory change.

---

## 4. Honest status

**Still over-capture.** 1.394× is better than 1.591× but not demonstrably
correct. 18,225 px still overlap the semantic garment mask — some is genuine
bow that SCHP labels clothing, some is adjacent dress. **Without approved
ground truth I cannot say the split, and do not claim this ratio is right.**

What is established:
- ✅ Refinement moves the boundary in the right direction, with evidence
- ✅ The bow survives intact — the trimming is boundary-only
- ✅ Fixture IoU *improved* (0.9880 → 0.9909), so this is not blunt shrinkage
- ❌ `neg_checked_garment` still leaks 870 px of the 1,064 total
- ❌ Correct recovery ratio unknown pending annotation

Per §15, I am **not** declaring success on increased pixel area, and the flag
remains off by default.

```bash
.venv/Scripts/python.exe scripts/run_v13_3_13_refinement.py   # GPU, ~4 min
```
