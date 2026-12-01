# V13.3.37 Broader Batch Validation

Twelve supplied files were authorized for V13.3.37. The exact approved badge-free uniform reference hash was verified as e391b663d22db6d0722b864eccda48e89f25349b7ceef4e9f03eae8b54d912f0. Approval covers this development batch. The original inputs are preserved byte for byte in the private evidence archive.

## Source screening

| Submitted file | Intake disposition | Finding |
|---|---|---|
| 16584.png | Historical duplicate | Exact match to V13.3.32 intake. |
| 18586.png | Historical duplicate | Exact match to V13.3.32 intake. |
| 18650.png | Historical duplicate | Exact match to V13.3.32 and reused in later development. |
| Bright Blue Bows School Portrait.png | Historical duplicate | Exact previous upload. Embedded metadata also labels it as generated media. |
| Uniform Portrait with Navy Striped Tie.png | Historical duplicate | Exact previous upload. Embedded metadata also labels it as generated media. |
| School Portrait with Striped Tie.png | Generated-media exclusion | Embedded PNG provenance labels ChatGPT-created trained algorithmic media. |
| Young Girl in Blue Checked School Uniform.png | Generated-media exclusion | Embedded PNG provenance labels ChatGPT-created trained algorithmic media. |
| Young Girl in Braided School Uniform.png | Generated-media exclusion | Embedded PNG provenance labels ChatGPT-created trained algorithmic media. |
| 19850.png | Source rejected | Visible softening, overlay at right edge and cropped hair support. |
| 27581.png | Source rejected | Soft scanned image with glare across the upper head. |
| 66549.png | Source rejected | Scan scratches cross the eye and face. |
| 78990.png | Eligible | Adequate face detail, eye visibility, crown, accessory and shoulder context for the profile. Slight print softness. No tilt correction applied. |

The audit records SHA-256, decoded RGB hashes and nearest image-hash candidates against local historical sources/uploads and protected inputs. Embedded provenance labels were inspected in the PNG manifest payload. Their certificate chains were not independently verified. This media is excluded from authentic-original validation. No supplied file exactly matched a protected dataset source. No protected case was processed.

All 12 detected faces met the numerical geometry gate. Physical source defects and provenance exclusions were applied independently of the geometry. Eligible 78990.png measured 231.5 original and 235.7 conditioned face pixels against the 160-pixel gate.

## Photographic result

The one eligible original completed one Qwen direct generation with the locked 512/384 configuration. The raw face, gaze, expression, hair, clips, bindi and visible earrings remain recognizable. SFace cosine 0.961312 is diagnostic only. Facial texture remains soft, as it was in the intake. Neck and shoulders are continuous. The checked uniform has a defined navy collar and centered placket, with some shoulder plaid bending and a pale inner neckline edge. No badge, tie, lettering or original pink garment is visible. The beaded necklace is missing. The raw is an accessory failure and remains diagnostic only. The finishing safeguard was exercised on the actual review record and refused the raw before matting. No new review photo was exported.

| Metric | Count |
|---|---:|
| Submitted | 12 |
| Historical matches excluded | 5 |
| Additional generated-media exclusions | 3 |
| Source rejected | 3 |
| Source review required | 0 |
| Eligible | 1 |
| Completed generations | 1 |
| Generation failures | 0 |
| Identity / uniform / anatomy failures | 0 / 0 / 0 |
| Accessory failures | 1 |
| Background / framing evaluated | 0 / 0 |
| Background / framing failures | 0 / 0 |
| Visually acceptable review candidates / approved | 0 / 0 |

First-pass acceptance was **0/1**. Background and framing are unmeasured on the failed raw. One eligible case cannot establish recurrence or production reliability. Nine more unused, authorized, good-quality originals are needed to reach ten eligible cases. The existing batch-only uniform reference approval is recorded.

The RTX 5050 run recorded 239.79 seconds total, with 36.38 seconds component loading, 23.40 seconds prompt encoding, 77.12 seconds denoising and 7.01 seconds decode. Peak CUDA allocated and reserved were 5,530.42 and 5,556 MiB, with 5,906.10 MiB peak sampled device memory. CPU intake replay took 0.167 seconds. Background processing and final export were skipped. Production latency and throughput are unmeasured.

## Offline verification completed

The isolated worker PID 16068 recorded Winsock denial 10013 and a matching Windows Filtering Platform event 5157 (record 4635032). Collection succeeded on retry. The temporary firewall rule was removed and Windows audit policy was verified restored to No Auditing. No generation was repeated.

## Accessory-policy correction and reassessment

Phase 1 defaults to removing personal neck accessories, including chains, beads and pendants, while preserving natural neck skin and anatomy. The school profile can set PRESERVE for an alternate neck requirement. Hair, facial, ear and school-uniform accessories are reviewed separately. Original clothing ties, badges and logos are replaced under the configured target-uniform rules. Missing required ribbons, glasses or earrings and defective neck anatomy continue to block finishing. Historical prompts and reviews are retained; future V13.3.37 Qwen runs use the explicit neck policy without changing the model, seed, steps, guidance or resolution.

The original 0/1 decision remains in the historical record. The new REMOVE-policy review is bound to the same raw SHA-256, 966d8149f11f6d85227be6da750c832d8c4fdaf3a29534ee403b5090bc275d4e. The missing necklace is now compliant. The recognizable face, clips, pigtails, earrings and bindi remain. The neck and shoulders are connected and the uniform is badge-free, with no visible original pink clothing. Minor plaid distortion and a narrow pale collar edge remain.

BiRefNet ran once on the existing raw. The first crop flagged the peripheral right pigtail against the input side at rows 282–293. A visually reviewed mandatory head boundary at raw y=258 includes the ears and facial landmarks. The crop still checks the entire face box and accessory boxes independently. The final crop [1, -22, 400, 477] adds only top background where needed and preserves the visible pigtails and shoulders. The same registered matte and full masters produced white, blue and custom #E8F0F8 previews at 384 × 480 and 240 DPI, all named 78990.png. A trace of edge softness and source color remains around fine hair. The final photographs qualify for review under the updated policy.

| Policy | Eligible denominator | Review candidates | First-pass visual acceptance | Explicitly approved |
|---|---:|---:|---:|---:|
| Historical preservation policy | 1 | 0 | 0/1 | 0 |
| Updated REMOVE policy, same generation | 1 | 1 | 1/1 | 0 |

The updated result counts one portrait across all three backgrounds. No additional Qwen run was made. BiRefNet loaded in 19.80 seconds, generated the matte in 1.53 seconds and ran in 28.62 seconds end to end. Peak CUDA allocated and reserved memory were 3,208.60 and 4,400.00 MiB. The CPU crop replay took approximately 0.50 seconds. Finishing worker isolation, deny event collection and Windows cleanup were verified. All 51 selected regressions passed, including approved-only export. Nine more eligible originals are needed before the ten-source pilot can conclude.
