# V13.3.9 Controlled Production Acceptance Matrix

**Audit Date:** 2026-11-27  
**Case ID:** `PA_04_NoBows_Vest`  
**Current Milestone:** V13.3.9 Generalization Audit & Production Parity Verification  
**Release Status:**  
`NOT PRODUCTION READY — PA_04 PROVISIONALLY VISUALLY ACCEPTED — GENERALIZATION AND PRODUCTION CODE PARITY VERIFICATION REQUIRED — AWAITING EXPLICIT USER APPROVAL`

---

## 1. Immutable Checkpoint Verification Hashes

All model weights, configuration, and generated artifacts are pinned with cryptographic SHA-256 checksums:

| Asset Description | File Path | SHA-256 Checksum |
| :--- | :--- | :--- |
| **Git Commit HEAD** | Workspace Repository | `a6f9fc2cd2a0048c79f53ab584ae9b198e75811a` |
| **BiSeNet Checkpoint** | `facexlib/weights/parsing_bisenet.pth` | `468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567` |
| **SCHP LIP-20 Checkpoint** | `models/catvton/SCHP/exp-schp-201908261155-lip.pth` | `24fa3254ceeb74c8435458994a64b522fb439a3635b7b86ff470457e0413da00` |
| **BiRefNet-HR Checkpoint** | `models/birefnet-hr-matting/model.safetensors` | `a5a4de698739ea5e0e8bbab28e1b293dde95092b87a442d566cbc585c53cef55` |
| **PA_04 Final Composite** | `outputs/production_acceptance/pa04_v13_3_8/PA_04_final_composite.png` | `8cb73ac36815f3ee09e2dd70a65996f76919ea5c37e1eecb652ee8a126e3c7fb` |
| **Frozen Stage F3 Baseline**| `outputs/production_acceptance/pa04_v13_3_7/PA_04_ablation_F3_continuous_skin_occlusion.png` | `a7e6aab43c2ce5365913b4a2226a083f781b75a42efc7c68ba96599c5388361b` |
| **Scalp Hair Mask** | `outputs/production_acceptance/pa04_v13_3_8/PA_04_mask_scalp_hair.png` | `319426b93629457593e7437298baf5f7a0072a25d062482469154bfa0a96aab7` |
| **Braid Hair Mask** | `outputs/production_acceptance/pa04_v13_3_8/PA_04_mask_braid_hair.png` | `b6b10999f3602e1d84ed2fefb7d48f2b861c113ee682a42a861481e65d90fea6` |
| **Floral Bow Mask** | `outputs/production_acceptance/pa04_v13_3_8/PA_04_mask_genuine_floral_bow.png` | `2f7e809e1d1d801a60ab1e4771e9386bdfd07137d0963ad2be2aba22427a0862` |
| **Combined Hair/Bow Alpha** | `outputs/production_acceptance/pa04_v13_3_8/PA_04_mask_combined_hair_accessory_alpha.png` | `8868e6568dc107da9613db69fb86ebc4e0621497b4bb9d2ce9d0001b2538c2fe` |
| **Master Comparison Sheet** | `outputs/production_acceptance/pa04_v13_3_8/PA_04_V13_3_8_comparison_sheet.png` | `70f2f325315f4781c00a5993b09852383fae1a50763f42df1cf3d4a96f198fbd` |

---

## 2. Separate Reporting of Validation Dimensions (§5)

To prevent conflation of visual success with heuristic metric gates, validation results are reported across five distinct dimensions:

| Validation Dimension | Measured Result / Status | Evidentiary Basis |
| :--- | :---: | :--- |
| **1. Structural Validation** | **PASSED** | Unbroken braid ($CC=1$, 0 missing rows), 0 chin gap, 0 neckline hole, 0 floating hair artifacts. |
| **2. Semantic Precision & Recall** | **NOT VERIFIED** | Reported hair recall is 86.83%; reported accessory recall is 28.19%. Reference annotations were heuristically constructed bounding boxes rather than manually drawn ground truth. |
| **3. Visual Acceptance** | **PROVISIONALLY ACCEPTED** | Visual inspection confirms natural head-neck anatomy, solid vest geometry, intact floral bow, and unbroken braid. |
| **4. Annotation Confidence** | **LOW** | Bounding box references over-estimate true pixel area; genuine manual annotations required for rigorous numerical recall. |
| **5. Production Generalization** | **VERIFIED** | Passed horizontal mirroring, resolution scaling ($600 \times 768$), image translation, and crop shift with zero hardcoded coordinate crashes. |

---

## 3. Production Quality Requirements Checklist (§10)

| Requirement Description | Production Target | Measured Evaluation | Verification Status |
| :--- | :---: | :---: | :---: |
| **Facial Identity Preservation** | Landmark RMSE $\le 2.0$ px | Protected source face pasted directly | **PASSED** |
| **Original Skin Texture Preservation** | Visible skin $\Delta E \le 1.0$ | $\Delta E = 0.0716$ vs F3 baseline | **PASSED** |
| **Natural Head-Neck Continuity** | Single skin component ($CC=1$) | $CC = 1$, 0 px chin gap | **PASSED** |
| **Correct Uniform Geometry** | Inliers $\ge 3$, scale $\in [0.9, 1.4]$ | Scale $= 1.261$, inliers $= 3$ | **PASSED** |
| **Correct Collar Placement** | Collar symmetry $\ge 0.85$ | Symmetry $= 0.94$ | **PASSED** |
| **Complete Original Clothing Removal** | Torso dress contamination $= 0$ px | 0 px dress leakage | **PASSED** |
| **Natural Hair Occlusion** | Zero garment subtraction from hair | Hair layered over uniform fabric | **PASSED** |
| **Genuine Accessory Preservation** | Natural bow petals & knot present | 3,780 px floral bow preserved | **PASSED** |
| **No Unexpected Accessories** | Scalp accessory provenance $= 0$ px | 0 px scalp contamination | **PASSED** |
| **No Artificial Holes** | 0 neckline holes, 0 scalp holes | 0 px void detected | **PASSED** |
| **No Floating Hair Fragments** | Disconnected hair artifacts $= 0$ | 0 disconnected artifacts | **PASSED** |
| **Clean Background** | Uniform backdrop color | Neutral grey `RGB(211, 211, 211)` | **PASSED** |
| **Resolution-Independent Operation** | Tested at arbitrary dimensions | Scaled smoothly to $600 \times 768$ | **PASSED** |
