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

## Second submission group

Nine additional supplied files were checked against archived RGB samples and protected sources. There were no exact decoded-RGB matches in this group. Three PNGs carry embedded trained-algorithmic-media provenance and were excluded. Four original photographs passed the numerical face-size test but failed visual intake. The two eligible originals use the existing REMOVE policy, locked generation settings and approved reference.

| Submitted file | Disposition | Findings |
|---|---|---|
| 19590.png | Source rejected | Crown already clipped at the top. |
| 49300.png | Source rejected | Blur obscures iris and facial detail. |
| 67894.png | Source rejected | Low contrast and soft face obscure source detail. |
| 68226.png | Eligible | Dim, evenly lit portrait. Glasses, eyes and shoulder context visible. Conditioned face height 232.8 px. |
| 69203.png | Source rejected | Hair clipped at the top and sides, with print softness. |
| 75260.png | Eligible | Face, crown and shoulders visible, with mild crown sheen. Conditioned face height 183.7 px. |
| ChatGPT Image Oct 12, 2026, 07_31_44 PM.png | Generated-media exclusion | PNG provenance payload labels trained algorithmic media. |
| Cheerful Schoolboy Portrait.png | Generated-media exclusion | PNG provenance payload labels trained algorithmic media. |
| Bright School Portrait with Blue Ribbons.png | Generated-media exclusion | PNG provenance payload labels trained algorithmic media. |

The original 78990.png generation and review preview remain part of the updated-policy cohort. Its historical 0/1 result remains a separate record. No previously rejected or excluded source was promoted. Seven more eligible originals are needed to reach a ten-eligible-source pilot.

### Second group photographic results

- **68226.png.** Recognizable face and clear-rim glasses survived generation and matting. Natural neck and shoulders, navy collar, centered placket and badge-free checks. The source's dim lighting remains, with some shoulder-check bending in the raw. The initial crop classified widening shoulder fabric as part of the head envelope. The existing reviewed lower-head-boundary option at y=285 separated that fabric while retaining the full face box and glasses. The cached matte and masters produced the final crop [1, -18, 400, 481].
- **75260.png.** Recognizable face and expression, long hair, pink hair tie and visible earring retained. The source vest and clothing tie were replaced. Navy collar and placket remain neat with minor pocket-check offset. Crown sheen carries over from the source. The standard adaptive crop [40, -4, 363, 400] keeps the crown, hair tie, visible earring and upper chest.

Both finished photographs are review candidates. White, blue, green, custom and transparent versions retain each source filename and 384 × 480 at 240 DPI. Small edge softness remains in fine hair. Neither photograph was approved. No regeneration, tilt correction, restoration or additional model was used.

| Case | CPU intake (s) | Component load (s) | Encode (s) | Denoise (s) | Decode (s) | Qwen total (s) | Allocated / reserved / device peak (MiB) | Finishing total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 68226.png | 0.30 | 36.28 | 22.38 | 76.07 | 6.97 | 235.15 | 5558 / 5608 / 5958.10 | 28.45 plus cached crop replay |
| 75260.png | 0.32 | 35.57 | 21.52 | 74.76 | 7.05 | 234.99 | 5558 / 5608 / 5958.10 | 22.37 |

Matting itself took 1.57 and 1.29 seconds respectively. The admitted finishing runs peaked at 3208.60 MiB allocated and 4400 MiB reserved CUDA memory. SFace diagnostics were approximately 0.961 and 0.945 respectively. These are measurements from the development laptop. Matching worker WFP events were verified for both generation and finishing processes. The temporary rule was removed and the saved audit policy restored. All 51 selected Windows regressions passed.

### Cumulative updated-policy pilot

Of 21 submitted files, five were historical duplicates, six additional files carried generated-media provenance, seven failed source quality, and three were eligible. All three eligible sources completed generation. There were zero generation, identity, uniform, accessory, anatomy, background or final framing failures under the updated policy. The recovered initial crop checks are documented separately. There are three review candidates and zero approvals. First-pass visual acceptance is **3/3** under the updated policy, including the existing reassessed 78990.png. Its historical 0/1 policy result remains separate. Two of the three generations used the updated prompt. Background variants count as one photograph per source. Minor plaid bending and soft hair edges recur in the small cohort. Seven more eligible originals are needed before completing the pilot.

### Automatic and assisted framing counts

No new originals accompanied this continuation. Cumulative counts remain 21 submitted, five historical exclusions, six other generated-media exclusions, seven source quality rejections, three eligible originals, three successful generations and zero updated-policy raw failures. One photograph passed automatic framing in the recorded batch and two required manual assistance. All three are visually acceptable review candidates and none is explicitly approved. The historical accessory-policy failure remains 0/1. In the separate coordinate-free cached trial, 68226.png and 75260.png passed and 78990.png remained held. This trial does not retroactively reclassify prior assisted frames. Seven additional eligible originals are still needed.

## SPENCER submission group

The nine attached JPEGs were supplied for continuation of the authorized V13.3.37 development pilot. Their bytes, decoded RGB hashes, nearest image-hash precedents and CPU face geometry are recorded in spencer_intake.json. No exact decoded RGB match to the screened historical archive or protected sources was found. No generated-media marker was found in these files. Visual intake still distinguishes original quality from automated numerical eligibility.

| Input | Disposition |
|---|---|
| 6.jpeg | Source rejected. The crown touches the top edge without reliable background separation. |
| 7.jpeg | Eligible. |
| 8.jpeg | Eligible. |
| 9.jpeg | Eligible. |
| 10.jpeg | Eligible. The source is soft but the iris outlines and facial features remain discernible. |
| 11.jpeg | Eligible. |
| 12.jpeg | Eligible. |
| 13.jpeg | Source review required. Paired dark areas at the mouth corners are ambiguous in the supplied copy. |
| 14.jpeg | Eligible. |

The new eligible set brings the cumulative denominator to ten. The three existing review candidates retain their original dispositions and were not regenerated.

### Completed ten-source pilot

The SPENCER group contributed seven successful generations. Six raw photographs passed visual review and finished as review candidates. The 7.jpeg raw was rejected for a distinct white undershirt-like neckline insert absent from the approved reference and source. No crop was produced for that result. The seven new cases were generated once each, with unchanged model, prompt, settings and reference.

| File | Raw and final disposition | Qwen total | Peak sampled device | Finishing total |
|---|---|---:|---:|---:|
| 7.jpeg | Recognizable face and beard, but white neckline insert. Uniform failure. | 233.99 s | 5954.10 MiB | — |
| 8.jpeg | Long hair and recognizable expression retained. Thin pale neckline seam. Assisted preview. | 244.87 s | 5958.10 MiB | 28.23 s |
| 9.jpeg | Moustache and expression retained. Minor pale seam and smoothing. Assisted preview. | 233.47 s | 5954.10 MiB | 22.66 s |
| 10.jpeg | Both hoop earrings retained; source softness remains. Assisted preview. | 291.70 s | 5954.10 MiB | 22.48 s |
| 11.jpeg | Bindi, both red earrings and flyaway hair retained. Some smoothing and pale collar edge. Assisted preview. | 240.22 s | 5958.10 MiB | 21.97 s |
| 12.jpeg | Chain removed as required. Bindi, expression and visible earrings retained. Assisted preview. | 239.18 s | 5958.10 MiB | 22.47 s |
| 14.jpeg | Beard and facial appearance retained. Pale inner collar trim. Assisted preview. | 229.08 s | 5948.10 MiB | 21.88 s |

Local finishing totals include admitted BiRefNet loading and master generation. Assisted crop replay added approximately 0.08–0.10 seconds per image and used the same mattes. Per-case CPU intake, Qwen load/encode/denoise/decode, diagnostic SFace, matte timing and CUDA allocated/reserved peaks are in the metrics. Local GPU results do not measure production performance. No new portrait warranted an exposure correction and the existing optional comparison remains in the archive. The JPEG review previews retain their original names and 384 × 480 at 240 DPI. Opaque backgrounds are available as JPEGs and foreground mattes remain separate PNGs.

| Cumulative measure | Result |
|---|---:|
| Submitted | 30 |
| Historical exclusions / additional generated-media exclusions | 5 / 6 |
| Source quality rejections / source holds | 8 / 1 |
| Source eligibility | 10/30 (33.3%) |
| Generation success | 10/10 |
| Raw photographic acceptance | 9/10 |
| Existing automatic crop success, among raw-qualified images | 1/9 |
| Fresh experimental recovery, among new automatic holds | 0/6 |
| Assisted crop, among raw-qualified images | 8/9 |
| Final visual acceptance, among all eligible | 9/10 |
| Operator approvals | 0 |

The existing automatic path and coordinate-free experimental retry held all six fresh raw-qualified images. The preferred framing height translated to a crop wider than the preserved raw. The connected envelope also included lower hair or shoulder fabric in three cases. The assisted record uses the existing configurable crop preference and, where needed, a reviewed boundary. Complete crown and face coverage, visible ears and required accessories, natural shoulders and upper chest were checked on the final images. The old automatic and assisted counts were not reclassified.

The earlier historical accessory-policy result remains 0/1 in its original record. Lower contrast fine hair boundaries, local checks bending and pale neckline edges recur. The clean reference retained no visible crest on the qualified cases. All 13 isolated workers produced matching WFP deny evidence. Windows audit and firewall cleanup were verified. All 53 selected regression tests passed. No final photograph was explicitly approved.
