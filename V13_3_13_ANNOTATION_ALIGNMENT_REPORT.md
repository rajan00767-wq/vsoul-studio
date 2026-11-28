# V13.3.13 PA_04 annotation alignment

The accepted source and all supplied mask counts match
`outputs/production_acceptance/pa04_v13_3_13/annotation_studio/export/`.
The similarly named `annotations_human/export/` directory contains the earlier
synthetic rehearsal, including an empty scalp hair mask. Both sessions were
preserved. The matching Studio export supplied the evaluation labels.

The 1199 × 1312 original has SHA-256
`1cdaab9831141cd9e27540db5e3ab4b1a5b683a0f377f19277b20f59f4789e44`.
The repository normalizer trims the top 11 rows, then takes the landmark-directed
aspect crop. The unique crop that reproduces the saved processing photograph
exactly is native `[94, 11, 1110, 1312)` in XYXY order. Lanczos resizes the
1016 × 1301 crop to 800 × 1024 with scale 0.787402 × 0.787087 and zero padding.
The alignment script verifies full RGB equality and uses pixel-centered nearest
neighbor for categorical masks. No passport crop participates in this comparison.

The annotation mask and source photograph share this transform. The Qwen
candidate has its own affine into the 800 × 1024 frame. Its rows are
`[1.26131838, -0.01239004, -97.31480121]` and
`[0.01239004, 1.26131838, -19.13553275]`. Applying that affine to source
annotations would misregister them.

| Region | Native pixels | Processing pixels |
|---|---:|---:|
| Scalp hair | 111,344 | 68,970 |
| Upper braid | 44,968 | 27,873 |
| Lower braid | 23,629 | 14,562 |
| Complete bow | 23,657 | 14,647 |
| Original dress | 252,829 | 129,459 |
| Exposed skin | 382,007 | 236,721 |
| Ambiguous | 7,234 | 4,469 |
| Contested | 2,205 | 1,373 |

Native and processing overlays align at the hairline, eyes, braid, bow and
neckline. Independently detected face landmarks differ from their projected
locations by 1.23–4.21 processing pixels across input resolutions. The
photographic replay itself is byte-identical. The forehead hairline remains
imprecisely annotated. Evaluation uses the union of the explicitly labelled
hair, bow, dress and skin, less all ambiguous and contested pixels. Fine
strands, gaps, background and all other unlabelled pixels remain unknown.

The alignment JSON, overlays with landmarks and actual photographs are
included in the evidence archive.
