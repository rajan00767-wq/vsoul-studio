# V13.3.13 — Partitioning Conservation Report

> V13.3.13 §3. **Conservation holds exactly.** The 3,127 px I called
> "unaccounted" were accounted for but unreported — my report's wording was
> wrong, the code was not.
> Harness: [audit_v13_3_13_conservation.py](file:///C:/AI/vsoul-studio/scripts/audit_v13_3_13_conservation.py)
> Guards: [tests/test_candidate_partitioning.py](file:///C:/AI/vsoul-studio/tests/test_candidate_partitioning.py) — 7 tests

---

## 1. Full pixel accounting

| Stage | Pixels | Components |
|---|---|---|
| Raw candidate pixels | **71,036** | 243 |
| Excluded by minimum-size filter (< 60 px) | **3,127** | 183 |
| **Entering partitioning** | **67,909** | 60 |
| Assigned to subregions | **67,909** | → 68 subregions |
| Unassigned after partitioning | **0** | — |
| Subregion overlap | **0** | — |

Verified identities:

- `excluded + entering = raw` → 3,127 + 67,909 = 71,036 ✅
- `assigned = entering` → 67,909 = 67,909 ✅
- `unassigned = 0` ✅
- `overlap = 0` ✅
- **`conservation_holds = True`**

**The 3,127 px gap is exactly the 183 components below the documented 60 px
minimum-size filter.** They are rejected by a documented stage before
partitioning begins, not lost inside it.

My previous report cited "pixels_in 71,036 / pixels_out 67,909" without naming
the filter between them, which made a documented exclusion look like a leak.
Corrected here, and the diagnostics now report both counts separately.

### Risk acknowledged

The 60 px filter could in principle discard a small genuine accessory — a thin
clip or a narrow ribbon tail. 183 components totalling 3,127 px averages 17 px
each, which is speck-scale, but the threshold is not validated against small
real accessories. Flagged rather than claimed safe.

---

## 2. Conservation guards (§3)

`tests/test_candidate_partitioning.py`, 7 deterministic tests, no models:

- subregions never overlap
- every entering pixel is assigned exactly once — and partitioning invents none
- the input/output gap is **exactly** the minimum-size filter
- a homogeneous component is returned unchanged (refine, never fragment)
- a component below `MIN_SPLIT_AREA` is never split
- partitioning is deterministic across runs
- two touching objects **do** separate — the capability the stage exists for

---

## 3. A real defect the tests exposed

The last test initially failed, and the cause was a genuine partitioner flaw,
not a bad test:

**The seed threshold was a single global fraction of `dist.max()`.** One large
open region raises `dist.max()` until smaller neighbouring objects fall below
the bar, receive no seed, and the component reports "single seed basin" and is
never split. Measured on a synthetic 56 px-radius blob abutting a wide field:
exactly one seed at the default scale.

Fixed by descending the threshold until more than one basin appears.

### And a regression that fix caused, caught before shipping

My first version of the descent started **coarse** (0.55) and broke at the first
multi-basin threshold. Fixtures passed — and the **real PA_04 case regressed to
316 px**, losing the entire recovered bow, because 0.55 fragments differently
from the 0.28 that works on real data.

Corrected to try the validated 0.28 operating point **first**, descending only
to rescue starved components. Both now hold: real case 21,624 px, fixtures 7/7.

This is worth recording as a process point: I had tuned a parameter against a
synthetic fixture and broken the real image, and only caught it because the real
measurement was re-run. Fixture-only verification would have shipped it.

---

## 4. A second fixture defect, also mine

The original "two touching objects" fixture drew a circle and rectangle as
overlapping regions of the **same** striped pattern. They overlapped by 901 px
but shared no colour boundary at the junction, so there was nothing to split —
it was not a test of partitioning at all.

Rebuilt to match the real geometry: the ornament is painted **over** the field,
so it has a genuine outline, which is the evidence partitioning uses.

---

## 5. Reproduction

```bash
.venv/Scripts/python.exe scripts/audit_v13_3_13_conservation.py       # GPU, ~2 min
.venv/Scripts/python.exe _run_tests.py tests.test_candidate_partitioning  # 7 OK
```
