# V13.3.32 School ID Batch Validation

## Cohort and execution

The final batch used nine newly supplied, explicitly authorized photographs and one reauthorized white-ribbon development control, `image(9).png`. All nine new files had distinct normalized RGB hashes. None matched the existing nine-entry protected list, which includes the six frozen regression cases, or the four previously registered development sources. Perceptual-hash screening also showed no close full-image match to the protected sources. This is a source-image overlap check. The report does not infer subject independence across unseen historical photographs or training sets.

The actual FastAPI application accepted one multipart batch with the checked uniform reference, preserved the uploaded filenames and processed jobs sequentially from Redis. Each GPU generation retained the parser-free 30-step baseline. The profile requested 384 × 480 px at 240 DPI, 7% headroom, upper-chest framing and solid `#E8F0F8`. All delivery candidates entered review.

Two earlier attempts with development controls generated no photographs. An invalid-background test had exposed a live-only application bug. Legacy per-job cleanup initialized a CUDA context in the API parent after the failed job, which then blocked the isolated worker's GPU admission. The API now skips that cleanup for isolated FASHN jobs. The invalid-background job on the ten-photo run failed without stopping the next job.

The first glasses portrait generated raw output, but the background guard found no alpha samples within one 16-bit code of zero. The background color was already exact at pixels whose opacity changes an 8-bit channel by less than half a code. The validator now recognizes those effectively clear samples and still checks their exact color. A deterministic replay found 66,407 such pixels and passed the background check without changing alpha. The source crown reaches the edge, so the replay remains review-required on framing. This correction did not change the image compositor or generate a new photograph.

## Per-image photographic review

| Uploaded filename | Visual class | Findings |
|---|---|---|
| `codex-clipboard-bde48ef3-39b6-4f61-afe4-8128d364f908.png` | Unsuitable input | The glasses and expression remain recognizable. The source crown touches the upper edge. Raw output has raised collar points and a distorted placket. The deterministic background replay still fails framing. |
| `codex-clipboard-f933417d-e70b-4eed-b957-c25b6bfcb9d4.png` | Visually acceptable candidate | Original smile, hair and earrings remain recognizable, the old tie is replaced, and the requested background and crop are present. Slight fabric distortion remains visible in the raw result. Operator kept it in review. |
| `codex-clipboard-69d34395-9bd6-458d-8b8d-4e26f8a3f8e4.png` | Unsuitable input | Original severe side shadow and blur obscure one eye and the face contour. Blazer and tie were replaced. The configured crop and background do not resolve the illumination deficit. |
| `16584.png` | Unsuitable input | Blurry, dark close-up gives little garment context, and the original neckline remains visible. Glasses survive, but framing has insufficient room for a useful uniform preview. |
| `18586.png` | Unsuitable input | The source clips the crown. The raw output preserves the smile but introduces an irregular pale insert and open placket. |
| `18650.png` | Major correction required | Skin tone and the two braids remain recognizable. Both yellow ties disappeared, and the plaid is distorted near the braid boundaries. |
| `80228.png` | Unsuitable input | The headband and hair survive and the original uniform appears replaced. The connected head envelope reaches the input edge, leaving inadequate safe headroom for the requested framing. |
| `84467.png` | Minor correction required | Blue glasses and expression survive and the old badge is no longer visible. The neckline and placket still require review for geometry and smoothing. |
| `85338.png` | Major correction required | The generated image lost the face entirely and broke garment geometry. The raw image is retained as failure evidence. |
| `image(9).png` | Minor correction required | Previously tested development control. White ribbon and smile remain visible. The tail reaches the crop edge, and the collar opening and fine strand edges need review. |

Visual acceptance was 1/10 (10%), or 1/9 (11.1%) among the newly supplied files. The other visual classes were two minor corrections, two major corrections and five unsuitable inputs. A visually acceptable candidate is a photographic review category. The user approved zero photographs in this batch.

Loss of the yellow braid ties on `18650.png` alongside the prior blue-bow failures shows that accessory changes recur in the raw generator, before matting or crop. Garment replacement and accessory preservation remain coupled in the admitted generation path. This batch did not establish a reliable independent correction. The blue-bow case stays review-required.

## Lighting and pose

The prior sunlight methods remained opt-in diagnostics. On `16584.png` the cheek luminance gap stayed at 18. On `85338.png` it fell from 34 to 26 and 24 with edge-aware and multi-scale correction. On the severely side-lit blazer portrait it fell from 139 to 121 and 115, with the shadow still obscuring facial detail. The methods left geometric features in place but could not recover original detail from the dark source. No Qwen lighting or pose edit was run.

On `80228.png`, the eye line and independently measured DWPose shoulder tilt both read about −2.59°. The existing expanded-canvas rotation reduced the observed eye-line roll to −1.55°. The corrected diagnostic retained the face, expression and headband, with visible border replication outside the original frame. It did not repair the source headroom or become a delivery image. Three other checked portraits abstained on insufficient shoulder confidence or disagreement. Out-of-plane correction and gaze remain unresolved.

## Runtime and recovery

All ten jobs wrote fresh raw GPU outputs. Eight reached `needs_review` and two failed the original background guard after generation. Five review jobs produced correctly sized school-ID crops. Deterministic background replays passed for both guard failures using unchanged mattes and retained review disposition. The batch driver saved all terminal states and then flagged the two failures. The current driver records mixed terminal states explicitly. The local application and Redis shut down, and the resident GPU worker exited cleanly.

| Measurement | Observed |
|---|---:|
| Upload to final terminal state | 817.99 s |
| Mean worker time across ten jobs | 81.66 s |
| Maximum worker time | 108.16 s |
| Successful cold worker jobs | 102.78–104.36 s |
| Cold FASHN load | 12.33–12.96 s |
| Cold BiRefNet load | 12.65–12.99 s |
| Successful warm worker jobs | 70.23–72.04 s |
| Highest device peak among jobs with metrics | 6,684 MiB |

The invalid-background test failed before generation. Two later per-image background failures retired their respective resident hosts. Their successors processed the next jobs, then reused FASHN and BiRefNet for later requests. The successful warm jobs reused weights with CPU/GPU transfers. Three GPU host PIDs and the later CPU diagnostic host have matching separate WFP deny records. The scoped rule was removed and the original No Auditing setting was verified by elevated AuditPol readback.

## Approval and release

The operator kept the offered earrings portrait in review. The live approved-only ZIP route returned 404 for the completed review candidates checked during the batch. V13.3.31's previously explicit approval applies to its original photo and export verification. No new photograph was approved on the strength of a visual category or a diagnostic SFace score.

The implementation can support a narrow supervised pilot with well-framed, evenly lit intake and individual review before export. The observed acceptance rate does not support broader deployment. Source retakes, accessory retention, collar and placket fidelity, and the face-loss failure remain release blockers. There is no capacity evidence for 3,000 images per day. The six frozen regression cases and the separate performance worktree were untouched. Twenty-nine focused tests passed.
