# V13.3.13 transformation presence root cause

Presence rejection happened before the SAM encoder or decoder. The localizer proposed a region covering the bow under both mirror and translation. The historical garment gate rejected the proposed footprint if at least 65% was garment consensus, at least 25% of the outer ring was garment, and less than 10% of that ring touched the source silhouette. The same image content crosses those cutoffs after fresh parsing and footprint generation.

The comparison archives raw SCHP clothing and hair probabilities, SCHP and BiSeNet labels, local seeds, footprints, semantic cue masks, and valid samples in the original 800×1024 frame. Mirror is inverted exactly, translation and crop-shift place only sampled pixels in their original positions, and resize uses nearest-neighbour for alignment, so some sampling disagreement is inherent on resize. Baseline and transformed probabilities are compared on the same shared, valid bow pixels. The forward bow reference is read after inference to score coverage and IoU.

The selected probe preserves the anatomy and RGB shape rules. It asks the existing RGB separation and cloth-repeat checks to adjudicate a parser garment veto if the majority of the seed is also supported by the separate legacy extraction. The tested majority requirement is a source-proposal agreement check. Those same legacy detections can be poor per-object ground truth, as the failed tail gates demonstrate. B recovers seed continuity by grouping supported components and C rejects repeated textile. Padding is excluded from presence features and from fitting its rectangular GrabCut inputs. Historical P2 decisions are measured before the extra experimental GrabCut calls to preserve the OpenCV RNG sequence.

Transported geometry tracks the reference closely while fresh end-to-end masks differ in class labels, probabilities and contours. Different parser labels in aligned mirror and translation support parser instability. Thresholded consensus and the selected foreground contour amplify it. Both the probability shift and the footprint geometry belong in the diagnosis.

| Suite B transform | Garment in footprint | Garment in ring | Silhouette in ring | Bow covered by footprint |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 52.64% | 25.90% | 0.73% | 96.01% |
| Mirror | 73.77% | 28.88% | 1.15% | 96.62% |
| Resize | 52.27% | 21.93% | 1.03% | 93.28% |
| Translation | 84.57% | 42.24% | 0.18% | 80.33% |
| Crop-shift | 45.28% | 17.37% | 2.47% | 96.57% |

Mirror changes 792 SCHP labels and 2,861 BiSeNet labels on valid reference bow pixels. Translation changes 253 and 4,750 respectively. The mean absolute SCHP clothing-probability change on these pixels is .0901 for mirror and .0772 for translation. Translation increases mean clothing probability from .832 to .899. These are per-pixel parser changes after undoing the known transforms. Suite A reproduces the transported bow with IoU 1.0000 for both cases, which provides a control for the coordinate mapping and compositor. This experiment does not attribute all residual segmentation error to one parser. Changed proposal footprints and positive prompt locations still affect the resulting masks.
