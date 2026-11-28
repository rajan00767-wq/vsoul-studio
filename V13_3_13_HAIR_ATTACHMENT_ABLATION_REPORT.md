# V13.3.13 — Hair Attachment & Skin Correction Ablation Report

> V13.3.13 §5. **Each of the three corrections does a distinct job**, and the
> attribution corrects my earlier framing.
> Data: [h_ablation.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/h_ablation/h_ablation.json)

---

## 1. Controlled ablation

Identical cached inputs, one code path, toggles applied by module-level
switches (`ABLATE_UNCONDITIONAL_HAIR`, `ABLATE_SKIN_REMOVAL`) that default to
the corrected behaviour and are set by no production path.

Legacy reference: accessory 15,841 px, skin-patch region 1,184 px, bow ROI 13,594 px.

| Arm | accessory px | garment overlap | **skin patch** | bow ROI | hair-protected |
|---|---|---|---|---|---|
| **A** G unchanged | 30,307 | 18,209 | **5,306** | 18,940 | 17,114 |
| **B** skin evidence only | 19,893 | 11,194 | **1,049** | 12,123 | 11,147 |
| **C** hair evidence only | 24,834 | 12,736 | **5,213** | 14,172 | 11,641 |
| **D** skin removal only | 26,282 | 17,542 | **1,580** | 17,568 | 16,812 |
| **E** Config H (all three) | 15,505 | 6,806 | **1,001** | 8,302 | 6,759 |

### Attribution vs arm A

| Operation | skin patch removed | garment overlap removed |
|---|---|---|
| **Skin evidence** | **4,257 px (80.2%)** | 7,015 px |
| Evidence-based hair protection | 93 px (**1.8%**) | **5,473 px** |
| Active skin removal | 3,726 px (70.2%) | 667 px |

---

## 2. What this corrects in my earlier account

I had implied the skin fix was the main driver of everything. The measurement
separates the roles:

- **Skin evidence is the primary skin-patch fix** (80.2%), acting at discovery
  so the skin never becomes a candidate.
- **Active skin removal independently removes 70.2%** of the same patch. The two
  overlap heavily — it is a redundant safety net at the refinement stage, not an
  additional 70%. Worth keeping: it catches skin that slips through candidacy,
  but it is not load-bearing on its own.
- **Hair-attachment protection removes only 1.8% of the skin patch but
  5,473 px of garment overlap.** It is a *dress-contamination* fix, not a
  skin fix. Arm C still carries 5,213 px of skin patch — hair protection alone
  would have left the visible defect untouched.

So the three are not redundant and not interchangeable: skin evidence fixes the
patch, hair evidence fixes the contamination, skin removal is defence in depth.

---

## 3. A cost this exposes

Bow ROI falls from 18,940 px (arm A) to **8,302 px** (arm E), while legacy holds
13,594 px. The corrections are trimming genuine bow along with the contamination.

Arm B alone (12,123 px) is closest to legacy's bow coverage, so the additional
loss comes from combining hair-evidence and skin-removal on top.

**This is a real trade-off and I am not claiming it is correct.** Without
approved ground truth I cannot say whether 8,302 px is under-recovery or whether
legacy's 13,594 px includes dress. It is flagged for the annotation package.

---

## 4. Reproduction

```bash
.venv/Scripts/python.exe scripts/run_v13_3_13_h_ablation.py   # GPU, ~3 min
```

Per-arm masks and skin-patch crops are exported to `h_ablation/`.
