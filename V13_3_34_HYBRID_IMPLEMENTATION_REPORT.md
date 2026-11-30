# V13.3.34 Phase 1 School ID Hybrid Implementation

## Intake and configurable routes

The development gate binds each source review to the exact uploaded SHA-256. An absent or ambiguous review returns SOURCE_REVIEW_REQUIRED. A verified face failure or explicit failed intake finding returns SOURCE_REJECTED. The optional FASHN intake manifest check runs before starting a GPU process. The isolated Qwen paths also enforce intake before loading weights. Existing YuNet geometry checks remain in place. Clarity, camera-facing appearance, gaze, lighting, complete hair, neck and shoulders and garment context were reviewed visually. No new numerical acceptance threshold was introduced.

The selected Phase 1 cases are the short-haired boy, 18650 with braids and yellow ties, and the earrings portrait with an original school tie. All have one observable face in the admitted screening. The braid portrait is unevenly lit but both eyes and the face remain visible, so its side lighting was explicitly judged manageable for this development comparison. 85338 was rejected for source clarity and unresolved lighting. Its earlier direct comparison is retained only as a stress-case record. The available glasses scan and crown-touching glasses portrait were not admitted as eligible Phase 1 cases. No substantial pose, gaze or lighting reconstruction was requested in the runs.

Route A uses original-source Qwen with explicit badge and tie options supplied by the review manifest. Route B uses the existing FASHN path and compatible raw archive. Route C is an isolated, opt-in one-pass Qwen edit of a verified FASHN intermediate. The refinement policy requires a valid face, reviewed identity, neck, shoulders and accessories, and a complete garment assessment with only minor fitting findings. The exact original source remains the identity comparison. It leaves unresolved, failed, and already refined candidates in review. The existing application operator approval and ZIP workflow remain separate. No automatic route switch or production default activation was added.

The boy's FASHN intermediate qualified for one bounded placket and fabric refinement. The 18650 FASHN intermediate failed accessory preservation and could not be used for refinement. The earrings intermediate retained a fitting review finding. No Qwen refinement was scheduled on it. A corrupted-face intermediate would be rejected before refinement.

## Previously completed matched evidence

The first direct Qwen boy result kept a recognizable face and gave a straighter button line and neater collar, with smoother skin and hair detail. The 18650 direct result retained both braid ties, the necklace and earrings. It also yielded a neater placket than FASHN, with changed badge lettering and smoother skin texture. Both remain review-required. On excluded 85338, Qwen direct generation retained a recognizable face while the exact-source FASHN run failed completely. The retained source texture is soft and noisy. This is a diagnostic result, outside the eligible cohort.

The shared checked top explicitly uses its reference badge and no tie. The scripts support explicit badge and tie choices. Other school designs and gender-specific configurations were not exercised. The archived FASHN comparisons match their source and reference hashes, seed 42 and 30-step claims. The Qwen runs use the admitted four-step adapter, seed 42, true CFG 1.0 and the original approved flat-lay reference. Original raw images remain uncropped in the evidence.

## Phase 1 photographic decisions

The boy and 18650 direct Qwen outputs were generated in the earlier V13.3.34 benchmark and reused after reviewing source eligibility. The guarded phase added only the boy refinement and the earrings direct comparison.

| Eligible case | A · Qwen direct | B · Parser-free FASHN | C · Conditional refinement |
|---|---|---|---|
| Boy | Minor defect. Neater collar, button line and checks than B, with smoother rendering of face and hair. | Minor defect. Recognizable face and natural shoulders, with a lower collar interruption and bent checks. | Rejected. Checks and placket are straighter in places, but the edit adds a collar insert and more visibly changes the face. |
| 18650 | Major defect for the approved uniform profile. Preserves both yellow ties, earrings and necklace. The plaid and placket are cleaner. The badge lettering differs and facial texture is smoother. | Major defect. Both yellow ties disappeared in raw generation and the plaid distorts near the braids. | Blocked on accessory loss. |
| Earrings | Major defect for the approved profile. Removes the old tie and generates a neater collar and placket. Badge lettering differs, the hair falls differently over the shoulders, and facial detail is smoother. | Minor defect. The smile and earrings remain recognizable and the old tie is removed. The placket and local checks still distort. | Blocked by an unresolved fitting finding. |

No output was approved. The comparison includes the existing, photographed FASHN review crops at 384 × 480 px and 240 DPI. Qwen direct and refinement images remain raw review evidence. An eligibility pass does not authorize background finishing or delivery for a result with unresolved identity, badge or anatomy findings.

| Case and route | SFace diagnostic against original | Denoise or sampling | Complete cold Qwen diagnostic | Device peak |
|---|---:|---:|---:|---:|
| Boy A | 0.965108 | 97.35 s | 310.35 s | 5,950 MiB |
| Boy B | 0.969477 | 63.66 s | Not applicable | 6,678 MiB |
| Boy C refinement stage | 0.943494 | 79.39 s | 239.09 s | 5,986 MiB |
| 18650 A | 0.915244 | 108.44 s | 318.13 s | 5,896 MiB |
| 18650 B | 0.919207 | 64.43 s | Not applicable | 6,684 MiB |
| Earrings A | 0.947020 | 76.24 s | 236.78 s | 5,902 MiB |
| Earrings B | 0.979764 | 63.95 s | Not applicable | 6,670 MiB |

The boy's hybrid denoising sum is 143.05 s across independently measured FASHN and Qwen stages. This does not include live switching and is not a hybrid end-to-end batch measurement. Qwen processes were sequential and cold. Prior FASHN resident runs established actual model reuse. Loaded-model Qwen warm latency, simultaneous residency, model switching and full hybrid batch stability remain unmeasured. The metrics preserve model loading, allocated and reserved GPU memory and archived BiRefNet timings. Intake lookup and file hashing took milliseconds on the selected files and exclude operator review and detector setup. SFace is diagnostic only.

## Route recommendation

Prioritize **Qwen direct for further supervised uniform-quality comparison**. It gave cleaner garment structure and retained the braid ties in this cohort. FASHN preserved more original facial detail on the earrings case and remains the available resident option for individually reviewed photographs. The one hybrid trial did not justify a second pass. A corrupted or accessory-damaged FASHN result must remain diagnostic-only. Any future direct Qwen attempt would start from the original subject.

Neither route is ready for automatic school ID delivery. Exact badge fidelity, facial texture, shoulder and neckline validation, broad eligible-source acceptance and sub-minute delivery remain open. This small sample and measured latency do not support either the 95% visual acceptance target or 3,000 photographs in four hours. No frozen case, prior model policy, separate performance worktree or production default was changed.

Forty-two focused tests passed, including exact-byte intake binding and rejection of face, neck, shoulder and accessory failures at the refinement gate. The Windows deny events were verified per isolated process. After the last run, the dedicated rule was removed and an elevated AuditPol readback confirmed restoration of the original No Auditing setting.
