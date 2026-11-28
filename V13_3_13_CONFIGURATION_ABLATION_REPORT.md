# V13.3.13 — Configuration Ablation Report

> V13.3.13 §4. **Neither improvement works alone. Both are required.**
> Data: [conservation_ablation.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/conservation/conservation_ablation.json)

---

## 1. The question

The partitioning report noted that watershed alone left bow recovery at 316 px,
which raised a fair challenge: perhaps the corrected lattice cue did all the
work and partitioning is redundant. Four arms on identical inputs settle it.

---

## 2. Result

Real PA_04, legacy bow-ROI baseline 13,594 px:

| Arm | candidates | accepted px | **bow ROI px** | recovery | garment overlap | sec |
|---|---|---|---|---|---|---|
| **A** veto fix only | 71,036 | 5,929 | **316** | 0.023 | 0 | 2.85 |
| **B** watershed only | 71,036 | 5,355 | **316** | 0.023 | 0 | 3.61 |
| **C** corrected lattice only | 71,036 | 6,517 | **316** | 0.023 | 0 | 2.88 |
| **D** both (Config F) | 71,036 | 33,695 | **21,624** | **1.591** | 21,597 | 3.68 |

**Watershed alone: 316 px. Corrected lattice alone: 316 px. Both together:
21,624 px.**

Neither is redundant, and neither is sufficient. The improvement is not
attributable to watershed, and not attributable to the lattice fix — it is
strictly their conjunction.

---

## 3. Why the conjunction is necessary

The two fixes address **different stages of the same failure**, and the failure
needs both cleared:

1. **Partitioning** separates the merged 42,454 px bow+dress blob into
   independently ownable subregions. Without it, ownership scores one object
   that has no single owner, and the bow is rejected with the dress. This is
   necessary but not sufficient — the isolated bow subregion still scored
   **+1.039 against a 1.2 accept threshold**, i.e. "uncertain", because
   `lattice_membership` charged it −1.0 for the dress's pattern.
2. **The corrected lattice cue** stops a region being charged for a lattice it
   merely *sits on* rather than belongs to. Without partitioning there is no
   isolated bow subregion for it to rescue — the cue correctly describes the
   merged blob, which genuinely does span the dress's lattice.

So B fails at ownership and C fails at granularity. Only D clears both.

---

## 4. Secondary observations

- **Candidate count is identical (71,036) across all four arms**, confirming
  both improvements act after discovery, and that neither changes what is
  proposed — only how proposals are grouped and judged.
- **Arms A, B and C all report zero garment overlap**, which §5 of the previous
  directive correctly identified as a veto signature rather than clean
  ownership. Only D admits garment-labelled pixels at all.
- Runtime cost of partitioning is visible in B and D (~0.8 s over A), measured
  precisely in the refinement report at **365 ms median** for the partitioning
  function itself.

---

## 5. What this does not establish

The 1.591× recovery in arm D is **over-capture, not proven correctness**. The
ablation shows which mechanism produces the recovery; it does not show that the
recovered area is right. That requires the approved annotation, and until then
the figure stays provisional.

Local boundary refinement reduces it to 1.394× — see
[BOUNDARY_REFINEMENT](file:///C:/AI/vsoul-studio/V13_3_13_BOUNDARY_REFINEMENT_REPORT.md).

```bash
.venv/Scripts/python.exe scripts/audit_v13_3_13_conservation.py   # GPU, ~2 min
```
