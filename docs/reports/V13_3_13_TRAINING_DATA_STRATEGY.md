# V13.3.13 training data strategy

## Planning estimates

The following are planning estimates, with no empirically established minimum. Count unique originals, not augmented views.

| Plan | Training | Independent validation | Sealed test | Total |
| --- | --- | --- | --- | --- |
| Proof of concept | 240 (145 positive, 95 negative) | 80 (45 positive, 35 negative) | 80 (50 positive, 30 negative) | 400 |
| Production candidate | 1,200 (720 positive, 480 negative) | 240 (135 positive, 105 negative) | 360 (180 positive, 180 negative) | 1,800 |

Target thin or long tails in about one third of positives and true matching-pattern examples in at least one fifth. These illustrative quotas can overlap. Put multi-bow and braid-tie scenes, scrunchies, partially occluded objects and each target type in both independent splits. Use at least half of negatives for hard cases such as hair strands, neckline edges, braids, narrow seams, striped or checked fabric, garment decorations and background ribbons. Include verified no-bow portraits under varied lighting, backdrops and visible skin tones.

Split by student identity, capture session, garment pattern family and image lineage before augmentation. Treat connected groups as indivisible or remove conflicts. Multiple poses of one image count as one observation for confidence intervals. Zero false detections in 180 independent negatives still allows about a 1.7% upper per-image failure-rate bound at 95% confidence. Reuse the four reviewed pilot images for development only where permission covers training and annotation scope meets the new schema. Freeze PA_04 as regression and exclude all protected sources and derivatives from fitting.

## Annotation and training

- Assign each visible accessory its own ID, type, mask, holes, loops, knot, each tail and tip. Preserve separate upper bows and lower ties. Mark disconnected visible fragments belonging to the same object and leave occluded anatomy unknown.
- Draw native-resolution boundaries and reviewed negative bands for hair strands, garment, skin and background. Keep ambiguity and unreviewed areas out of both loss and metrics. Confirm absence by reviewing the full sampled image. For rendered leakage, use a separately verified garment extent and registered plate.
- Use assisted outlines as drafts with source attribution and mandatory human correction. Reject uncorrected automatic masks. Double-review thin boundaries and matching-pattern cases. Independently verify the sealed negatives. Record permission, label versions and hashes. Time and adjudicate the first 30 development labels.
- Train the supervised cross-entropy/Dice baseline on approved real masks. Compare any rights-cleared transfer encoder to a random-initialized baseline. Apply boundary supervision and a tail auxiliary loss on reviewed parts. A later targeted soft-clDice ablation can measure continuity, but must also check disconnected false branches, tip loss and merges. [Original clDice paper](https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_Segmentation_CVPR_2021_paper.html)
- Use native-scale local crops with context around attachment. Preserve each visible tip in mapped overlapping tiles. Training-only synthetic composites can vary pose, occlusion, material and illumination using cleared source assets. For matching-pattern fixtures vary folds and placement while sharing the underlying fabric texture. Start with no more than one third synthetic examples per minibatch as a planning cap, then fine-tune on real data. Mine false alarms from development only. Independent real validation and test remain separate from synthesis, mining and threshold selection.

Estimate 8–18 minutes per positive and 3–7 minutes per negative, plus 25–40% review and adjudication. Budget about 50–130 person-hours for the proof of concept and 225–560 for the production candidate. Acquisition, permission verification and registered render preparation are separate. Refine counts and estimates from disagreements and learning curves, especially exact matches of accessory and garment texture.
