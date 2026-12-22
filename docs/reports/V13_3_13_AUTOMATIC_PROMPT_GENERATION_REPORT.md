# V13.3.13 automatic accessory prompt generation

The benchmark accepts source RGB, frozen SCHP and BiSeNet labels, BiRefNet
matte, and existing accessory proposals. The PA_04 labels are opened only after
S0–S4 masks and selection scores are computed. No annotation array, component
position or coordinate enters the localizer, SAM predictor, or candidate
selector.

The localizer intersects paired existing proposals and excludes consensus
hair, anatomical skin, and matte background. It groups nearby reliable seed
pixels, scales its neighbourhood to image dimensions, and requires structural
hair contact or agreement of all three existing proposals. A portrait can
produce no qualifying region. Each region has a tight prompt box and a larger
crop with garment context. Region proposal order is independent of image side
and the code builds a separate prompt set for each qualifying region.

Positive prompts are separated interior distance-transform maxima of the
reliable seed. Negative points identify consensus hair, skin, nearby
unseeded garment and background, with strong edges excluded from the
negative point pool. Green dots mark positives and red dots mark negatives.
Gold rectangles show prompt boxes and blue rectangles show encoder crops.
All prompt coordinates in metrics.json are in the local crop except the
outer processing-space XYXY crop itself.

S1 uses seeded GrabCut with these same source cues. S2 adds the local box
and positive points to official SAM. S3 adds negative points. S4 calls SAM
in multimask mode with the S3 prompts, then compares predicted IoU, retained
seed coverage, existing proposal support, local edges, and penalties for
protected anatomy, background, and unseeded cloth. It logs every candidate
and raw score. It performs no human-IoU mask selection. A model-predicted IoU
is used only as an internal predictor score.

Synthetic fixtures supply known hair, garment, face and matte layers as
stand-ins for semantic outputs. Their accessory truth is held for evaluation,
though the constructed surrounding masks are cleaner than real parser
outputs. The two additional portraits are non-frozen and have visual-only
masks. Their existing semantic evidence was prepared in a separate process.
If the legacy extractor encounters an array-valued predicate, the smoke-only
fallback uses automatic discovery and its boundary-refined mask, with an
empty legacy slot. That fallback is recorded per portrait and never modifies
the application extractor.
