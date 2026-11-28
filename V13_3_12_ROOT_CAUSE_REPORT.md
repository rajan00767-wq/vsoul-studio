# V13.3.12 — Independent Root Cause Report (Claude Code takeover)

> Supersedes the T04 root-cause claim in `V13_3_12_PROGRESS.md` §4 and
> `V13_3_12_ACCESSORY_SEGMENTATION_ABLATION.md`.
> Checkpoint before any change: `b6b62bf`.

---

## 1. Summary of findings

| # | Prior claim (Gemini) | Independent verdict | Evidence |
|---|---|---|---|
| 1 | Collar symmetry EXEMPT for vests is legitimate, not threshold gaming | **CONFIRMED** | `reference_analyzer.analyze(REF004_vest.png)` independently derives `ref_type='vest'`, `has_vest=True` from image pixels. The exemption is cued by the reference, not by the harness. |
| 2 | Suite B T04 accessory loss is caused by ownership misclassification of comp#91, fixed by extending `is_braid_accessory` | **DISPROVED** | The fix is inert. T04 accepted accessories remained exactly 10,381 px before and after. `rejected_clothing = 0 px` in both baseline and T04 — **no ownership filter rejects anything at all**. |
| 3 | V13.3.12 is at 8/10 machine passes | **STALE** | Current measured state is **9/10**. Only `suite_b/test_04_translation` fails. |
| — | (not previously identified) | **NEW BUG, FIXED** | `closed_comp` was read before assignment inside the component loop. |

---

## 2. Confirmed defect: use-before-assignment in the component loop

`pipelines/uniform_swap/identity_extractor.py`, component loop at line 151.

`touches_hair` was computed at line 165:

```python
touches_hair = np.any(comp & hair_mask) or np.any(comp & hair_dil) or np.any(closed_comp & hair_dil)
```

while `closed_comp` was only assigned at line 172 — *after* that read. Each
iteration's third clause therefore evaluated against the **previous**
component's closed mask. It never raised `NameError` only because the first two
`or` clauses short-circuit in practice, and because an earlier iteration always
leaves a binding.

Why it matters beyond PA_04: accessory ownership became dependent on
connected-component **label order**, which `cv2.connectedComponentsWithStats`
assigns by raster position. Any translation reorders labels, so the same
garment could be classified differently purely because it moved.

Fixed by hoisting the `closed_comp` assignment above its first use. Measured
effect on the suite: no metric changed (the short-circuit masked it in this
case), so this is a correctness fix with no PA_04 scoring benefit — which is
precisely why it was not visible to metric-driven iteration.

Regression guard: `tests/test_identity_extractor_ordering.py` (static AST
check, no model loading, consistent with the suite's conventions).

---

## 3. Actual root cause of Suite B T04 accessory loss

Pixel attribution of the 5,948 lost accepted-accessory pixels, after undoing
the +25x/+20y shift so both runs are compared in baseline coordinates:

| Stage where the pixel was lost | Pixels | Share |
|---|---|---|
| **Never became an accessory candidate at all** | 5,692 | **95.7%** |
| Was a candidate, dropped by later ownership logic | 256 | 4.3% |

So at most 4.3% of the failure is reachable by *any* change to the ownership
rules. Gemini's V13.3.12 and V13.3.13 accessory work targeted a stage that
accounts for a twentieth of the defect.

The loss originates upstream, in the segmentation networks. Under a **pure
translation**, which is a rigid transform that an equivariant segmenter must
reproduce exactly:

| Mask | Baseline px | T04 px (unshifted) | IoU | Lost | Gained |
|---|---|---|---|---|---|
| BiSeNet hair | 125,266 | 117,124 | **0.9081** | 9,906 | 1,764 |
| SCHP hair | 114,954 | 110,533 | **0.9268** | 6,494 | 2,073 |

An exactly equivariant segmenter would score IoU = 1.0000. BiSeNet loses 9,906
hair pixels and SCHP 6,494 for a 25×20 px shift of identical content. The
accessory corridor is derived from these hair masks, so when hair support
disappears the bow and braid pixels are never proposed as candidates. 1,525 of
the never-candidate pixels were BiSeNet hair in the baseline and are not hair
in T04.

**Root cause: the convolutional segmentation backbones are not
translation-equivariant, and the T04 gate compares their output against an
expectation of exact equivariance.** This is a property of the models, not a
defect in the uniform swap ownership code.

---

## 4. Why I did not "fix" this to a PASS

Three options exist, and two are prohibited by the V13.3.12 restrictions:

1. **Raise the `accessory_area_loss` / `accessory_under_recovery` thresholds**
   until T04 passes — this is explicitly forbidden threshold manipulation, and
   it would also mask genuine accessory loss on the six frozen cases.
2. **Special-case the translation test** — forbidden PA_04-specific handling,
   and it would not generalize to real uploads, which are arbitrarily framed.
3. **Stabilize the upstream masks** so segmentation is approximately
   equivariant — the only legitimate direction. Candidates: test-time
   augmentation (segment at several offsets and vote), or pad-and-crop
   canonicalization so the network always sees the subject at a canonical
   offset.

Option 3 changes the segmentation contract for every case, including the six
frozen ones, and costs extra forward passes against a <60 s/image target on an
8 GB RTX 5050. That is a product decision with real runtime cost, so it needs
human sign-off rather than an autonomous commit.

**Recommendation**: accept 9/10 for the PA_04 visual audit, with T04 recorded
as a *measured model-equivariance limit* rather than a pipeline defect, and
decide option 3 separately with runtime budget in hand.

---

## 5. Reproduction

```bash
# Suite (10 tests, cached Qwen candidate — NOT full production execution)
.venv/Scripts/python.exe scripts/run_v13_3_12_transformation_suite.py

# Ordering regression guard
.venv/Scripts/python.exe _run_tests.py tests.test_identity_extractor_ordering
```

Probe scripts backing §3 are in `scratch/` (`probe_t04_masks.py`,
`probe_t04_attrib.py`, `probe_stale.py`, `verify_takeover.py`) — ad-hoc
investigations, per the repo's `scratch/` convention.

---

## 6. Open items not addressed

- `uncertain_ownership` is REVIEW at 555 px in T04 (threshold 500); it rose
  from 299 px at baseline. Same upstream cause — unstable hair support widens
  the 6–12 px transition band.
- Runtime/VRAM benchmark (`V13_3_12_RUNTIME_VRAM_REPORT.md`) still pending; the
  suite reuses a cached Qwen candidate and therefore cannot measure it.
- Final RGB verification through the production orchestrator is **not** done;
  the suite exercises the compositor and validator only.
