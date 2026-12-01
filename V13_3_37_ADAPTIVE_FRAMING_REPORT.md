# V13.3.37 Adaptive School ID Framing

The opt-in profile keeps 384 × 480, 240 DPI, the wider V13.3.36 crop settings and the existing face-resolution gate. Dimensions, DPI, headroom and chest preference are configurable. It uses YuNet face observations and the existing face-connected matte envelope. The crown and face must fit, neck and shoulder context requires recorded visual review, and the crop reserves upper-chest space. The planner allows peripheral braid ends and clothing to leave through the bottom. A reviewed accessory split by a crop boundary still requires review. The recorded accessory boxes are visual checks for the cached examples, not automatic recognition.

| Cached case | V13.3.36 disposition | V13.3.37 disposition | Original / conditioned / raw face height |
|---|---|---|---:|
| Short-haired boy | Wider crop passed | Same crop coordinates [53, -28, 447, 464]. Crown, face, shoulders and upper chest retained. | 547.8 / 215.8 / 227.6 px |
| Yellow braid ties | Crop withheld because braid ends extended below it | Crop [57, -9, 372, 385] retained both ties, face, crown, neck and shoulders. Braid ends remain in the matte and full master. | 179.8 / 184.8 / 182.4 px |
| Earrings | Crop withheld for face resolution | Held at CPU intake. The original face meets the 160 px criterion, the planned preprocess does not. No final crop. | 171.3 / 141.4 / 144.0 px |

The CPU intake binds the review to source bytes and detects a face on the original and on the actual locked Lanczos resize. Original resolution shortfall rejects at intake. A shortfall specific to preprocessing returns an actionable profile or source-framing review. A generated defect still gets its own post-generation check. The current replay does not change Qwen preprocessing, reduce the face gate, or enable a production route.

White, blue, green, custom HEX and transparent variants reuse one registered raw and matte per case. The replay uses existing finishing, keeps the experimental RGB correction separate, and verifies background registration, original filename, dimensions and DPI. In the braid comparison the ends are visible on the full master and cropped in the preview. Both yellow ties and the necklace remain visible. Earrings and fine hair remain in the earrings master. Fine edge fidelity remains limited by the registered matte, with a faint rim visible on darker backgrounds. The school ID previews remain review required.

CPU intake, framing and export timings are in framing_metrics.json. Cached replay did not launch Qwen, BiRefNet or a GPU worker. Prior-phase inference and isolation evidence is carried as provenance.
