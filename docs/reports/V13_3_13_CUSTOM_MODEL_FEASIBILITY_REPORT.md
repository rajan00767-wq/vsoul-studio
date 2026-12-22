# V13.3.13 dedicated accessory segmentation feasibility

## Recommendation

Prototype **MobileNetV3-Small with a compact U-Net decoder, a high-resolution boundary head, and a small instance-centre/offset head**. Use random initialization unless a specific encoder checkpoint is cleared for the intended commercial use. This is an engineering recommendation. No performance has been measured for the proposed network.

The frozen B4 pilot achieved 97.81% precision, 73.36% recall, 72.17% owned IoU and a 1.110 s warm median. It left false pixels on two of five no-bow poses. Even with reviewed crops and clicks, Tiny recovered only 50.55% of the reviewed white ribbon-tail pixels on average. Small recovered 51.81% while lowering overall raw IoU. Retain SAM2.1 Tiny as the comparison control. These results cover four development portraits. [Instance benchmark](V13_3_13_INSTANCE_DISCOVERY_REPORT.md) · [Alternative model benchmark](V13_3_13_ALTERNATIVE_MODEL_BENCHMARK_REPORT.md)

## Proposed system boundary

1. Run on source RGB. A coarse pass predicts per-pixel accessory types, uncertain areas and instance centres. It can propose bounded native-resolution crops and emit a confident empty result. Crops derive only from predictions and source geometry. Pad and overlap tiles to preserve long ends. Keep uncertainty distinct from verified absence.
2. Use the same lightweight features for local boundary prediction and instance separation. Output masks for each bow, ribbon, braid tie and scrunchie, with ribbon-tail part coverage. Use hair, garment, skin and background as explicit competing classes. Separate near-touching objects with learned boundaries and centre offsets.
3. The candidate replaces handcrafted accessory proposals, grouping and their pre-SAM presence stage after validation. Preserve SCHP and BiSeNet semantic roles, BiRefNet matte, Qwen target garment responsibilities and Porter-Duff complementary coverage. Keep independent face protection and garment/source ownership validation. Only evaluate Tiny as optional refinement if automatic prompts measurably improve a locked error slice within the total latency budget.
4. Score raw and owned masks. Require ≥95% precision and recall, ≥90% IoU, zero false accessory pixels on all verified negatives and <1 s warm accessory-stage runtime. Report worst image and transform. As proposed thin-ribbon operational gates, require ≥85% visible tail recall, ≥90% tip retention and no visible braid interruption. Confirm these thresholds before coding. Use verified registered garment plates to judge ≤0.1% garment leakage and ≥0.98 facial similarity. Unsupported gates block promotion. Neither manual prompts nor known object counts enter production.

## Bounded proof of concept

Time and double-review the first 30 development annotations. Lock source rights, labels and identity/session/garment splits before training. Use one architecture, up to 40 epochs per run and a maximum of three runs. Run an RGB baseline with cross-entropy and Dice, a boundary/tail-head ablation on the same schedule, then either a cleared transfer-initialization comparison or a fixed-seed repeat. Freeze the chosen model once before the sealed test. Compare automatic results to frozen B0/B3 on equivalent valid domains. Compare thin tails to the Tiny oracle capability as a separate diagnostic, with a proposed improvement target of ≥10 percentage points on a new common slice. Preserve all zero-false negative cases and measure actual complete-stage runtime. A failed trial returns for a cost decision before expansion.

If training is uneconomic, retain the existing frozen service path only where it passes current quality gates. Route uncertain or visibly incorrect accessories to human review or use the original source-preserving outcome where the service permits. Keep Tiny as an offline review aid. Universal promotion and matching-pattern generalization remain unverified.

This is a feasibility study against checkpoint 7c32aa9. No training, model download, inference, diffusion or production change occurred.
