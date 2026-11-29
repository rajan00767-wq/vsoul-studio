# V13.3.13 transformation validation

All ten historic PA_04 transformation cases ran using the final offline
stabilized path. The validator and its thresholds were unchanged. Suite
A transports the already registered RGB plates, source evidence and
frozen raw P2 mask in one sampling frame, then replays the stabilized
path. This isolates coordinate transport. The older geometry harness
re-registered garment, so its results are historical context rather than
a byte-parity comparison. Suite B reruns the existing semantic models,
the opt-in legacy scalar correction, H discovery, P2 presence/positive
SAM and existing garment registration against the transformed cached
candidate. No Qwen candidate generation ran.

| Transform | A verdict | A accessory pixels | B verdict | B accessory pixels | Valid source pixels |
|---|---|---:|---|---:|---:|
| Baseline | Fail | 14,810 | Fail | 14,810 | 819,200 |
| Mirror | Fail | 14,810 | Fail | 0 | 819,200 |
| 600 × 768 | Pass | 8,329 | Fail | 8,441 | 460,800 |
| Translation +25/+20 | Fail | 14,808 | Fail | 0 | 778,100 |
| Crop shift up 30 | Fail | 14,810 | Fail | 15,933 | 795,200 |

The unchanged validator yields **1/10 pass**. A's full-size failures
include the strict `white_edge_halo` gate. The A translation accessory
mask is identical to its forward reference. B baseline reproduces the
final RGB byte for byte, but older per-object and color gates still flag
missing altered bow segments. The table preserves those failures.

B mirror and translation each generate a region whose crop covers the
entire transported bow reference. Both regions are rejected as garment
continuation before SAM decoding. The translated photograph also triggers
a 42-pixel severed-braid gate. Thus the detector path is sensitive to
source transforms even where the A transported anatomy is present.
B scale gives .9635 accessory IoU against its forward reference; B crop
shift gives .9087. B translation and mirror give zero.

Every invalid fill pixel matches RGB (211, 211, 211), with zero effective
garment, skin and joint alpha. Both crop-shift results reach source row
993, the final valid row, with 800 visible foreground pixels on that row.
The 30 rows below it are intentionally invalid. The validator still
checks the bottom of the full canvas and reports floating torso and a
31-pixel bottom gap. Its threshold and expected decisions were retained.
No protected face pixels become fully background in any of the ten cases.

The evidence includes the valid-domain masks, frozen and recomputed
affines, full photographs, native canvas crops, RGB errors, per-case
gate outputs and measured stages. The result points to presence
instability under transformed parser evidence, plus a separate
validator-domain issue on crop padding. It does not support production
acceptance.
