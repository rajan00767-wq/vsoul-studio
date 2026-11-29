# V13.3.13 semantic accessory discovery

Grounding DINO Tiny processed 20 original or transformed source images and 11 synthetic garment lookalikes. Every image used the same phrase list: hair bow, hair ribbon, hair tie, hair scrunchie and hair accessory. The runner uses .25 box and text thresholds and class-agnostic NMS at .50. It crops to the sampled valid domain and restores coordinates to the transformed source frame. No annotation, known object count or filename enters discovery. Scoring later associates each detection with at most one annotated object at box IoU ≥.50.

| Detector result | Count |
| --- | ---: |
| Matched boxes | 22 |
| Unmatched boxes | 45 |
| Missed reviewed objects | 8 |
| False boxes on the verified real negative | 10 |
| Unmatched boxes whose reviewed area is at least half garment | 12 |
| False boxes on 11 synthetic negative fixtures | 13 |

Box precision is 32.84% and recall 73.33%. The double-bow baseline finds both bows and one lower tie, leaves the other tie unmatched and returns one extra box. The translated white ribbon has no target match and four extra boxes, including a garment-only detection. The verified no-bow photo gets two false boxes in every pose. Text outputs include bare hair and mixed accessory phrases even when the prompt list is restricted. No post hoc text filtering or threshold retuning was applied.

Some false boxes are geometrically stable. The two no-bow translation boxes match the transported baseline boxes with average .966 IoU. In white translation, three of four boxes match their transported baseline boxes with mean .977 IoU, while the true accessory still has no match. Baseline agreement does not establish object correctness. Unreviewed pixels in unmatched positive-image boxes are identified separately. The real and synthetic negatives can be judged for false detections independently of that partial pixel coverage.

The fixed semantic arm fails precision, recall and zero-false requirements and does not advance. Discovery returns boxes, so false accessory ownership pixels are unmeasured. [Official IDEA-Research repository](https://github.com/IDEA-Research/GroundingDINO) · [Grounding DINO Tiny checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
