# V13.3.13 — Dress Fragment Root Cause Report

> V13.3.13 §3–§4, §8. **The visible pink fragments are NOT in the accessory
> mask.** 5,204 of 7,561 pink pixels lie outside it — they arrive via the
> **hair mask**.
> **Not fixed.** Root cause traced; the fix I attempted did not work and is
> reported as ineffective rather than claimed.
> Data: [dress_contamination/](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/dress_contamination/)

---

## 1. §3 — the "16 px" figure, corrected

You were right that 16 px cannot describe the visible fragments. That number
was measured **only inside the collar evaluation domain**
(`registered_collar`), which stops well above the lower braid.

My first whole-image measurement was also wrong. It keyed on SCHP's *source
garment label*, giving 376 px whose largest blob had median RGB **[12, 9, 10]**
— black hair, not pink dress. The visible fragments are not labelled garment in
the source, so a label-based test cannot find them.

Measuring by **appearance** instead — genuinely pink fabric in the composite,
excluding skin and excluding brown hair (RGB ≈ [107,72,55], which a loose hue
window wrongly admits):

| Quantity | px |
|---|---|
| **Pink fabric in the composite** | **7,561** |
| Inside the accessory mask | 2,357 |
| **Outside the accessory mask** | **5,204** |
| Number of separate pink blobs ≥ 30 px | **42** |
| Largest blob | 1,397 px |

---

## 2. §4 — where the fragments come from

Provenance of the 5,204 pink pixels **outside** the accessory mask:

| Origin | px |
|---|---|
| **Matches original source exactly (≤8)** | **3,543** |
| Matches raw candidate (≤8) | **0** |
| Blended | 1,661 |
| Raw candidate is itself pink there | **11** |

The raw Qwen candidate renders a clean navy vest. **The pink is original
source content, pasted into the composite by a protected-identity layer other
than the accessory mask.**

The compositor merges accessories into the hair layer
(`original_hair_mask | accessory`), and that joint layer composites source RGB.
So the **hair mask is carrying dress pixels**: the braid lies directly on the
floral dress, and wherever the hair mask over-reaches by a few pixels it brings
dress fabric with it.

This also explains the bow looking "fragmented": 42 separate pink blobs is not
one ornament with gaps, it is an ornament plus dozens of independent
dress speckles scattered along the braid.

---

## 3. The fix I tried, and why it failed

I implemented `prune_detached_fragments` on the reasoning that genuine bow
parts are **structurally attached** to the braid while dress speckles are
isolated islands — deliberately not a size filter, so a thin ribbon tail
touching the braid survives and a large unattached blob does not.

**It removed nothing.** Accessory area was 15,646 px before and after.

Reason: every fragment lies **within 26 px of hair**, because the braid runs
directly through the contaminated region. Structural attachment cannot separate
them, because on this subject the dress, the braid and the bow are all mutually
adjacent.

The function is committed but **disabled by default** (`prune_detached=False`).
I am not claiming it as a fix.

---

## 4. What the real fix has to address

The fragments are **hair-mask over-reach**, not accessory ownership. A correct
fix must act on the hair layer, and it must distinguish:

- braid hair (dark, RGB ≈ [12,9,10] to [52,46,47])
- floral dress (pink, R−G > 45 with elevated blue)
- genuine bow fabric (also pink floral — **identical palette to the dress**)

Colour separates hair from dress cleanly. Colour **cannot** separate bow from
dress, which is exactly what §4 says. That requires structural evidence that
distinguishes the bow as one connected ornament around the knot from speckles
strung along the braid — and my attachment test was too permissive to do it.

I have not implemented this. Attempting it without the approved annotation
would repeat the pattern of the last several rounds: a plausible-looking change,
a number that moves, and no way to tell whether genuine bow fabric was
destroyed.

---

## 5. §8 — metrics reconciliation

| Figure | Earlier report | Package | Authoritative |
|---|---|---|---|
| Accessory px | 15,505 | 15,646 | **15,646** |
| Garment overlap px | 6,806 | 6,947 | **6,947** |
| Registered collar px | 94,089 | 115,246 | see below |
| Legitimate occlusion px | 14,065 | 35,222 | see below |

**The 141 px difference** (15,505 → 15,646): the earlier figure predates the
outer-silhouette contested-band fix in `refine_region`, which stopped
refinement from acting on enclosed bow interior. That change returned 141 px of
bow fabric. Both numbers are correct for their commit; **15,646 is current.**

**The 21,157 px collar difference** is a domain difference, not a
contradiction. The package's `metrics.json` embedded an **older**
`collar_accounting.json` captured before `registered_collar` was clipped to the
BiRefNet subject matte. The clip removed exactly the background region outside
the shoulders. **94,089 is current**; 115,246 is the stale unclipped domain.

One authoritative JSON is now generated **from the exact final composite**:
`dress_contamination/authoritative_metrics.json`, including the composite's own
SHA-256.

### Provenance of the current measurement

| Field | Value |
|---|---|
| Commit | `796ee71cb6c24e819c2d19ec13e19002158d3399` |
| Branch | `v13.3-production-stabilization` |
| Working tree clean | **false** (experimental work in progress) |
| Source SHA-256 | `a8a232bb3769810e…` |
| Candidate SHA-256 | `221851887c7ce199…` |
| **Final composite SHA-256** | `37e2aa770040b6e6…` |
| Output | 800×1024 |
| Inference | **cached candidate, NOT fresh diffusion** |
| Peak torch allocated | 3.424 GB |
| Production defaults changed | **false** |

---

## 6. Honest status against §3's five defects

| Defect | Status |
|---|---|
| 1. Skin wedge between collar and braid | **Not fixed** — visible in the latest composite |
| 2. Distorted floral bow | **Not fixed** — 42 fragments, cause traced to hair-mask over-reach |
| 3. Detached pink fragment on vest | **Not fixed** — same cause |
| 4. Dress fragments around lower braid | **Not fixed** — same cause, 5,204 px quantified |
| 5. Minor hard neck boundary | **Not re-measured** this round |

Nothing in this round improved the photograph. What changed is that the cause
is now located in the right layer, and the measurement that will verify any fix
is correct.

```bash
.venv/Scripts/python.exe scripts/audit_v13_3_13_whole_image_dress.py   # GPU
```
