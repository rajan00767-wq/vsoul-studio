# V13.3.13 alternative model benchmark

Production promotion remains rejected. The isolated run reused four reviewed development portraits and five poses, with identical reference-derived crops, boxes and positive points across the three segmenters. Match selection used model confidence, and scoring used the reviewed valid domain. Prompts were available only in the capability phase. Grounding DINO ran separately from RGB and the same fixed five phrases. Models ran sequentially on native Windows with existing PyTorch and CUDA. There was no Qwen residency in the benchmark processes, no diffusion and no training.

| Model | Raw precision | Raw recall | Raw IoU | Positive image/pose cases with IoU ≥90% | Mean long-tail recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| SAM2.1 Tiny | 98.84% | 90.09% | 89.15% | 4/15 | 50.55% |
| SAM2.1 Small | 97.90% | 90.56% | 88.84% | 5/15 | 51.81% |
| HQ-SAM ViT-B, Transformers conversion | 63.26% | 32.82% | 27.56% | 0/15 | 10.20% |

Tiny and Small miss 95% recall and 90% aggregate IoU. HQ-SAM misses precision, recall and IoU. The raw segmentation phase has no automatic negative test because an empty reference has no oracle prompts. Grounding DINO gives 32.84% box precision and 73.33% box recall at one-to-one IoU ≥.50, with 10 false boxes across the five verified no-bow poses and 13 on 11 synthetic negatives. Box scores are a separate task from raw mask IoU. Negative false accessory pixels, owned candidate masks and end-to-end subsecond performance were not evaluated for these alternatives.

## Combination decision

Phase 3 required an alternative segmenter to gain at least five percentage points on mean tail recall with at most a two-point raw-IoU loss, plus a semantic arm meeting 80% box precision and recall with zero real negative boxes. Small's tail gain was 1.26 points and its raw IoU declined 0.31 points. Neither alternative meets the segmentation condition. Grounding DINO also fails its condition. C0 remains the archived B3 control with 97.96% owned precision, 73.00% recall, 71.91% IoU and three of five clean negative poses. C1 and C2 were not run. B4's thin growth was not added.

Retain Tiny as the capability control. Small offers somewhat better transform consistency and one additional passing positive case, while offering little ribbon gain. Neither supports migration. For separate approval, benchmark a dedicated lightweight accessory instance segmenter with a high-resolution thin-boundary head and a background/garment rejection output. Training data should include human-reviewed instance masks with complete tips, loops, knots, braid ties and gaps, plus independently reviewed hair, skin and garment edges. Collect confirmed negative portraits and hard negatives such as plaid, florals, necklines, narrow seams, braids and cloth that shares the accessory pattern. Use permission-cleared originals. Assign held-out identities, attire patterns and capture sessions before training. Use controlled scale, mirror and shift augmentation with valid masks and full tail support. Size the final collection from error rates and uncertainty on a separate pilot, with representation for each positive and hard-negative stratum. The current four development portraits are insufficient for training or claims of generalization.

Rendered quality and identity remain unsupported. Matching-pattern generalization remains unverified. The source and prior evidence stay frozen. The benchmark closes one round. Regression verification passed 47 focused tests.
