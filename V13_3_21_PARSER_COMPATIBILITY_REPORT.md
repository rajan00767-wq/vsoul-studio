# V13.3.21 FASHN parser compatibility

At pinned FASHN revision 7c0f10a, person and garment are independently parsed. The publisher parser accepts RGB input, internally resizes to 384×576 (width × height), normalizes with ImageNet statistics, and returns a 2D native-input-size integer class plane. Optional logits are 1×18×H×W. The try-on caller needs label IDs, not logits. For tops the selected labels are top, dress and scarf. Bottoms use skirt, pants and belt. One-pieces use the union. Face, hair, jewelry, bag, glasses and hat are identity categories.

Maskless mode still constructs and calls the parser for both inputs. It disables person masking in the preprocessing call. Flat-lay mode uses a dummy garment pose and disables garment image masking. Masked mode changes person conditioning and needs valid garment and occlusion labels. These details do not certify a parser-free or class-incomplete variant. [Upstream inference code](https://github.com/fashn-AI/fashn-vton-1.5/blob/7c0f10af3f91ad4048fe9729c470a13ef905d25a/src/fashn_vton/pipeline.py) [Publisher label definitions](https://huggingface.co/fashn-ai/fashn-human-parser#label-definitions)

| ID | FASHN class | Evidence in installed VSoul models | Semantic disposition |
| --- | --- | --- | --- |
| 0 | background | SCHP background and BiSeNet background. Matte supports separating foreground extent | Direct coarse, face parser ignores out-of-domain body |
| 1 | face | BiSeNet face, ears and face features. SCHP Face includes neck | Combined evidence to avoid false neck |
| 2 | hair | Both parsers identify hair, with different edges | Direct coarse, fine occlusion unverified |
| 3 | top | SCHP upper-clothes plus coat cues. BiSeNet cloth has no garment type | Combined, coat and jumpsuit ambiguous |
| 4 | dress | SCHP dress | Direct at coarse class level |
| 5 | skirt | SCHP skirt | Direct at coarse class level |
| 6 | pants | SCHP pants | Direct at coarse class level |
| 7 | belt | No independent belt class | Missing |
| 8 | bag | No independent bag class | Missing |
| 9 | hat | SCHP and BiSeNet hat | Direct coarse |
| 10 | scarf | SCHP scarf and some neckwear; no scarf/tie equivalence established | Ambiguous |
| 11 | glasses | SCHP sunglasses, BiSeNet glasses | Combined, semantic scope differs |
| 12 | arms | SCHP left/right arms | Direct union, hands boundary unresolved |
| 13 | hands | SCHP glove is not a hand class | Missing |
| 14 | legs | SCHP left/right legs | Direct union |
| 15 | feet | SCHP shoes/socks are not bare feet | Unsupported |
| 16 | torso | Neither full-body parser identifies equivalent exposed torso | Missing |
| 17 | jewelry | BiSeNet has limited earrings and necklace classes, no broad jewelry label | Partial only, unsupported as a global class |

BiRefNet is opacity-only and cannot restore the missing IDs. SAM2 returns prompt-conditioned regions without class semantics. Exact local SCHP and FaceXLib BiSeNet weights are uncleared. No independent commercially permitted compatible parser is established, and missing label IDs were not filled with guessed classes. No adapter was written or run.
