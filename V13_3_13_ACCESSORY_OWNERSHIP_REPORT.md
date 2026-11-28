# V13.3.13 — Accessory Ownership Report

> V13.3.13 §3. Resolves the 653 px checked-shirt leak **without** sacrificing
> patterned-accessory recovery, and investigates the 0.8178 dark-bow worst case.
>
> [!IMPORTANT]
> **Synthetic-fixture results below remain valid.** But on the real PA_04 image
> this configuration **destroys the genuine floral bow** (13,594 px → 316 px),
> because the bow rests on the dress and semantic garment membership acted as a
> hard veto. Numbers here measure fixture behaviour, not photographic
> correctness. See [GROUND_TRUTH_RECONCILIATION](file:///C:/AI/vsoul-studio/V13_3_13_GROUND_TRUTH_RECONCILIATION_REPORT.md).
>
> After the §5 veto fix, fixture results are: 11/11 positives, **10/11**
> negatives clean, 1,178 px leak (`neg_checked_garment` still leaks 870 px).
> The table below predates that fix.
> Modules: [texture_evidence.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/texture_evidence.py), [accessory_discovery.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/accessory_discovery.py) — **opt-in, wired into nothing**
> Harness: [run_v13_3_13_ownership_v2.py](file:///C:/AI/vsoul-studio/scripts/run_v13_3_13_ownership_v2.py)

---

## 1. Result across all 22 fixtures

| Config | pos recall | pos IoU | positives found | negatives clean | total leak | worst positive |
|---|---|---|---|---|---|---|
| D (no texture evidence) | 0.9966 | 0.9907 | 11/11 | 9/11 | 1,604 px | 0.9755 |
| **E (texture evidence)** | **0.9966** | **0.9907** | **11/11** | **11/11** | **202 px** | **0.9755** |

Both checked-garment leaks go to **zero**, every negative is clean, and recall
is **bit-identical** — not merely "acceptable", but unchanged to four decimals.

| Negative fixture | D leak | E leak |
|---|---|---|
| `neg_checked_shirt` | 653 px | **0 px** |
| `neg_checked_garment` | 749 px | **0 px** |
| other 9 negatives | 0 px | 0 px |

---

## 2. Why it does not reject patterned accessories

The spec is explicit that accessories must not be rejected for containing
repeating patterns. The cue is therefore **not** "does this region contain a
pattern" but **"does this region's pattern continue into its surroundings"**:

- A check square of a checked **shirt** is one tile of a lattice that continues
  across the whole torso → high continuity → garment.
- A checked **bow**'s pattern **stops at the bow's boundary** → low continuity →
  accessory.

Both new cues (`pattern_continuity`, `lattice_membership`) are
**negative-only**: they can argue *against* accessory ownership, never for it,
so an accessory is never penalised for its own texture.

Verified on the paired fixtures, which exist precisely so that any
"pattern ⇒ garment" rule would fail:

| Positive | Recall D → E |
|---|---|
| `pos_checked_bow` | 1.0000 → **1.0000** |
| `pos_striped_bow` | 0.9932 → **0.9932** |
| `pos_patterned_ribbon` | 0.9997 → **0.9997** |
| `pos_accessory_sharing_garment_colour` | 0.9993 → **0.9993** |
| `pos_accessory_surrounded_by_garment` | 1.0000 → **1.0000** |
| all six original positives | unchanged |

`pos_accessory_sharing_garment_colour` is worth noting: a bow in the garment's
exact hue, where colour carries *zero* signal and only the boundary separates
them. Recovered at 0.9993.

No weight was tuned against the checked-shirt fixture. The continuity floor
(0.55) and both weights were set once from the cue's definition and not revisited
per fixture.

---

## 3. The 0.8178 dark-bow worst case, investigated (§3)

Texture evidence does **not** change it — identical min 0.8178, mean 0.9754
under both configs. So it is a separate mechanism, and I measured it rather than
assuming:

| Perturbation | hair px | truth absorbed into `hair_high` | candidate recall | final recall |
|---|---|---|---|---|
| identity | 12,250 | 0 | 0.9984 | 0.9984 |
| dilate 2px | 14,652 | 0 | 0.9101 | 0.9101 |
| dilate 4px | 17,009 | 115 | **0.8178** | **0.8178** |
| shift 3×2 | 12,250 | 7 | 0.9399 | 0.9399 |

Two conclusions:

1. **The loss is at discovery, not ownership** — candidate recall and final
   recall are identical at every perturbation. Ownership never discards a
   discovered dark-bow pixel.
2. **Mask absorption is not the main cause.** Only 115 px of 2,547 are swallowed
   by dilated confident hair, yet recall drops by 18%. The real cause is
   **colour proximity**: the dark bow is (28,26,34) against hair (45,32,28) — a
   LAB separation near the 26-unit discovery threshold. Dilating the hair mask
   shifts the hair colour reference enough to erode that marginal margin.

The comparison fixture confirms it: `pos_floral_bow`, same geometry but vivid,
holds **0.9575** at dilate-4px where the dark bow falls to 0.8178.

**This is an inherent contrast limit, not a tuning error.** Lowering the
26-unit threshold to recover it would re-admit garment at the same distance —
the exact trade the earlier versions lost. I have not touched it. A principled
fix would use the local *boundary* rather than global colour distance for
low-contrast objects; that is a new cue, and I am reporting it rather than
fitting a constant to one fixture.

Worth keeping in proportion: 0.8178 worst-case under an adversarial 4 px mask
dilation, versus the production path's **0.5447** candidate recall from a mere
25×20 px translation.

---

## 4. Fixture coverage against §3

| §3 required case | Fixture | Verdict |
|---|---|---|
| Checked garments | `neg_checked_garment` | ✅ 0 px leak |
| Striped garments | `neg_striped_garment` | ✅ 0 px |
| Floral printed garments | `neg_floral_garment` | ✅ 0 px |
| Repeating patterns on genuine ribbons | `pos_patterned_ribbon` | ✅ 0.9997 |
| Checked bows | `pos_checked_bow` | ✅ 1.0000 |
| Striped bows | `pos_striped_bow` | ✅ 0.9932 |
| Dark accessories on dark hair | `pos_dark_bow` | ✅ 0.9984 (0.8178 under 4px dilation, §3) |
| White ribbons on light clothing | `pos_white_ribbon`, `neg_light_garment_near_white_collar` | ✅ 0.9755 / 0 px |
| Accessories surrounded by garment | `pos_accessory_surrounded_by_garment` | ✅ 1.0000 |
| Accessories sharing garment colour | `pos_accessory_sharing_garment_colour` | ✅ 0.9993 |

All six original positives preserved, as required.

---

## 5. Status

- **Opt-in.** `enable_texture_evidence` defaults to True *within the
  experimental module*, which itself is wired into no production path.
- Synthetic fixtures only. This establishes algorithm behaviour under exact
  ground truth; it is **not** evidence of photographic correctness on real
  images. That is the §2 integration measurement.
- Cost: pattern continuity adds two Sobel passes and a histogram per component;
  lattice membership adds an autocorrelation over the garment bounding box.
  Measured in [RUNTIME_OVERHEAD](file:///C:/AI/vsoul-studio/V13_3_13_RUNTIME_OVERHEAD_REPORT.md).

```bash
.venv/Scripts/python.exe -I scripts/run_v13_3_13_ownership_v2.py   # CPU
.venv/Scripts/python.exe _run_tests.py tests.test_accessory_v2     # 7 OK
```
