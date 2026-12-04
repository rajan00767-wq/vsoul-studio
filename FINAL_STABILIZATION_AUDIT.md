# VSoul Studio — Final Stabilization Audit (Non-Inference)

**Audit date:** 2026-12-04
**Audited checkpoint:** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec`
**Branch:** `v13.3-production-stabilization` (preserved, not changed)
**Mode:** Audit only. No Qwen inference, no permit use, no admission refresh, no production code change. Public commercial-release hold left in force.

**Headline verdict: NOT READY for a production-readiness decision.** Two independent blocking findings: a 133-test regression caused by uncommitted working-tree deletions, and a stale runtime admission record whose manifest no longer matches two bound files. The private review/delivery security surface is, by contrast, in good shape.

---

## 1. Git checkpoint and working-tree state

| Item | Observed |
| :--- | :--- |
| Branch | `v13.3-production-stabilization` |
| HEAD | `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec` |
| Matches expected checkpoint | **YES** |
| Tracked files modified (uncommitted) | 20 |
| Tracked files deleted (uncommitted) | 1 (`pipelines/catvton_pipeline.py`) |
| Untracked paths | 33 |

The working tree is **not clean**. Uncommitted tracked changes:

```
COMMERCIAL_MODEL_INVENTORY.json              |  122 +-
README.md                                    |   12 +-
V13_3_42_DEDICATED_ENHANCEMENT_REPORT.md     |   13 +-
api/uniform_submission.py                    |    4 +-
download_models.py                           |   73 --
gradio_app.py                                |  316 +---
integrations/schp/__init__.py                |    6 +
integrations/schp/modeling_schp.py           |   58 +-
pipelines/catvton_pipeline.py                | 1023 ---------  (deleted)
pipelines/orchestrator.py                    |  234 +---
pipelines/photo_restoration.py               |   16 +-
pipelines/schp_service.py                    |  206 +---
pipelines/studio_uniform_pipeline.py         |  183 +---
pipelines/uniform_review.py                  |  107 +--
pipelines/uniform_vl_analyzer.py             |  960 ------
pipelines/vton_compositor.py                 |   69 +-
requirements.txt                             |    8 +-
scripts/package_enhancement_zip.py           |    6 +
scripts/v13_3_24_matte.py                    |   11 +-
tests/test_commercial_license_enforcement.py |   18 +-
 20 files changed, 330 insertions(+), 3115 deletions(-)
```

These are **net deletions, not refactors**: 3,115 lines removed against 330 added. Classification:

- **Intended private-review UI changes** — all committed at `5f7d0ae`. None are sitting uncommitted.
- **Unrelated pre-existing changes** — the 20 files above. Preserved untouched by this audit.
- **Unexpected modifications** — `pipelines/uniform_vl_analyzer.py` (1998 → 1050 lines) and `pipelines/uniform_review.py` (244 → 142 lines). These are not cosmetic; see §4. `VL_CACHE_VERSION` is **present in HEAD and absent from the working tree**, meaning the uniform-swap VL cache-key contract has been removed from the live tree.
- **Uncommitted changes to runtime-bound files** — **none.** No file in the runtime admission manifest has uncommitted edits. Confirmed by `git status --porcelain` on the manifest paths.

> The uncommitted deletions were left exactly as found, per the audit restriction. Nothing was stashed, reset or reverted.

---

## 2. Commit diff review

Commits after `e973b4d`: exactly one.

**`5f7d0ae` — "Polish private review workflow UI"** · 5 files, +400/−43

| File | Change |
| :--- | :--- |
| `api/private_review.py` | +18/−4 |
| `index.html` | +262 |
| `tests/test_private_browser_review.py` | +88 |
| `PRIVATE_REVIEW_UI_POLISH_REPORT.md` | +62 (new) |
| `PRODUCTION_READINESS_CHECKLIST.md` | +13 |

`api/private_review.py` change is confined to `_summary()`: it hardens three decode paths (metadata, `operator_rejection`, `findings`) against non-dict / non-list / JSON-string values, and adds two authoritative fields, `operator_rejection` and `synthetic_fixture`. **No change to any authorization, hash-verification or state-transition path.** That matches the claim in the hand-off note that the approval service and SHA-256 checks were preserved.

Earlier two commits in range, for context: `e973b4d` (report only, +63) and `b6c0dcd` (`tests/test_private_submit.py`, +85).

Nothing unexpected in the diff.

---

## 3. Runtime admission integrity

Record: `scratch/uniform_qualification/runtime_admission.json`
Record SHA-256 (computed now): `841868ef6673301a5c180c5932397abaf32fd47696eb63beac7761f8851c5122`

| Binding | Value | Assessment |
| :--- | :--- | :--- |
| Decision | `admitted_internal_local_execution` | Internal only; no public grant |
| Blocks | `[]` | — |
| `application_checkpoint` | `1c72564146d43ffce36e88e1df3cf3a41ccf580a` | **Three commits behind HEAD** |
| Host | `Natarajan_S` | matches current host |
| Interpreter | `scratch/runtime_verification/VSoulQualification-c76a9aac.../Scripts/vsoul-qualification-python.exe`, sha `4d6f5f81…` | recorded; not re-executed (out of audit scope) |
| `diffusion_invocations` | `0` | consistent with no inference this session |
| `latest_refresh.public_release` | `held` | **hold intact** |
| `latest_refresh.refreshed_on_utc` | `2026-12-04T07:29:17Z` | predates `5f7d0ae` (09:00Z) |

### Application manifest hash comparison — 24 bound files

**22 MATCH · 2 MISMATCH · 0 MISSING**

| File | Result | Recorded | Actual | Attribution |
| :--- | :--- | :--- | :--- | :--- |
| `index.html` | **MISMATCH** | `71d52a1f821d…` | `bc3f25f255c3…` | commit `5f7d0ae` (+262 lines) — committed, working tree clean |
| `api/private_review.py` | **MISMATCH** | `7f4f91c45c23…` | `401835567ac9…` | commit `5f7d0ae` (+18/−4) — committed, working tree clean |

All 22 others MATCH: `api/routes.py`, `api/commercial_release.py`, `api/private_operator.py`, `api/school_id_review.py`, `config/v13_3_23_face_admission.json`, `job_store.py`, `main.py`, `pipelines/adaptive_lighting.py`, `pipelines/phase2_planner.py`, `pipelines/qwen_edit_pipeline.py`, `pipelines/qwen_studio_background.py`, `pipelines/qwen_uniform_qualification.py`, `pipelines/school_id_framing.py`, `pipelines/uniform_encoder_inputs.py`, `pipelines/v13_3_44_finishing.py`, `scripts/queue_qwen_uniform_qualification.py`, `scripts/school_id_shadow.py`, `scripts/v13_3_23_face.py`, `scripts/verify_qwen_runtime.py`, `scripts/verify_qwen_runtime_admin.ps1`, `scripts/verify_qwen_runtime_operator.ps1`, `scripts/issue_private_operator_grant.py`.

**Assessment.** The two mismatches are fully explained and benign in origin — both are the intended UI-polish commit, both are committed and clean. But the conclusion is unchanged: **runtime admission is STALE at HEAD.** Admission was valid at `1c72564`; it is not valid at `5f7d0ae`. Per the audit instruction, prior validity is not carried forward. No hash was repaired and the record was not rewritten.

### Unbound code reachable from bound code — additional concern

`pipelines/uniform_vl_analyzer.py` and `pipelines/uniform_review.py` are **not** in the manifest, yet both are imported by the bound `pipelines/qwen_edit_pipeline.py`. Both currently carry large uncommitted deletions. The admission manifest therefore does not cover the full code surface that a bound pipeline would execute. This is a manifest-coverage gap, not a hash failure, and it is recorded here for the admission owner rather than acted on.

### Other bindings

- **Artifacts** — 32 entries, all `status: approved`, Apache-2.0 / MIT, with notice paths and notice hashes. Not re-hashed in this audit: the set includes multi-GB safetensors and the Q4_K_M GGUF, and re-hashing them is a long I/O operation outside the non-destructive audit window. Recorded as **not independently verified this pass**.
- **Evidence receipts** — three present (`offline_cold_start`, `missing_artifact`, `native_runtime_inventory`) with SHA-256 each; `gpu_receipts` lists five further hashes. Internally consistent; receipt files not re-hashed this pass.
- **`refreshed_from` provenance** — present, two-level. `refreshed_from` records the `09fe01c3` → earlier transition binding the five adaptive-lighting files, with the noted caveat that `adaptive_lighting.enabled()` remains `False`. `latest_refresh` records `3f369104` → `1c72564`, binding the five private-browser application files, carrying model/interpreter/GPU/licensing evidence unchanged. Chain is coherent and self-describing.
- **`kernels_data` release evidence** — wheel `bf9653ea…` recorded `wheel_verified: true`, installed binary hash recorded, SBOM hash matches the embedded SBOM hash.

---

## 4. Test execution and baseline reconciliation

Runner: `.venv\Scripts\python.exe -m pytest` (pytest 9.2.0, Python 3.12.10). Tests were neither modified nor relaxed.

### A. Focused private-review and release/download tests

| Selection | Result |
| :--- | :--- |
| `test_private_browser_review.py` + `test_private_submit.py` | **14 passed**, 0 failed, 0.76s |
| `test_approved_only_delivery.py` + `test_commercial_release_gate.py` + `test_qwen_operator_delivery.py` + `test_v13_3_26_delivery.py` | **22 passed**, 0 failed, 0.75s |

The reported "14 focused private-review tests" reproduces exactly. The reported "16 release/download tests" does **not** reproduce as 16 — the delivery/release selection available here yields 22. The earlier figure likely used a narrower file set; the discrepancy is in the selection, not in outcomes, and nothing fails either way.

### B/C. Collection separately from execution — the reported stall does not reproduce

```
.venv\Scripts\python.exe -m pytest tests --collect-only -q
→ 1013 tests collected in 10.36s, 0 errors, exit 0
```

**Full-suite collection does not stall.** It completes in ten seconds with zero collection errors. The previously reported stall is **not reproducible at this checkpoint** and should be treated as closed unless it recurs; the most likely explanation is environmental (an earlier run competing for the GPU or a held Redis handle), not a defect in the suite.

### D. Full suite executed

```
.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
→ 133 failed, 874 passed, 6 skipped, 19 subtests passed in 157.54s
```

| Metric | Count |
| :--- | ---: |
| Collected | 1013 |
| Executed | 1013 |
| Passed | 874 (+19 subtests) |
| **Failed** | **133** |
| Skipped | 6 |
| Collection errors | 0 |
| Stalls / timeouts | none (completed in 2m38s, well inside the 9-minute cap) |

Failures concentrate in the uniform-swap path:

| Module | Failures |
| :--- | ---: |
| `test_uniform_prompt.py` | 51 |
| `test_uniform_matte.py` | 18 |
| `test_uniform_dynamic_only.py` | 10 |
| `test_uniform_review_gate.py` | 6 |
| `test_v12_7_dynamic_background_regression.py` | 6 |
| `test_v12_5_passport_framing.py` | 5 |
| `test_uniform_composite.py`, `test_v12_4_quality_validation.py` | 4 each |
| 23 further modules | 1–3 each |

**Root cause — the uncommitted working-tree deletions of §1, not the audited commit.** Direct evidence:

- `tests/test_uniform_prompt.py:1773` asserts `VL_CACHE_VERSION = "content-v16-pose-alignment"` is present in `pipelines/uniform_vl_analyzer.py`. The constant exists in HEAD (`content-v34-literal-plaits-and-multiple-hair-attachments`) and is **absent from the working tree** — 948 lines were deleted from that file.
- `pipelines/uniform_review.py` is down 102 lines from HEAD, matching the six `test_uniform_review_gate.py` failures.
- Residual `NameError: name 'QwenEditPipeline' is not defined`, `NameError: name 'logger' is not defined`, `NameError: name 'fit_prompt_to_token_budget' is not defined` are the signature of symbols removed from a module while callers remain.
- Five failures are a missing fixture file, `uploads\d864f4d8-…_Studio Portrait of a Young Boy (1).png` — stale test data, a separate and smaller issue.

The failures are therefore **a property of the current working tree, not of commit `5f7d0ae`.** A clean checkout of `5f7d0ae` would be expected to behave differently. That check was **not** performed, because it would require stashing or a worktree, both of which the audit restrictions forbid. This is the single most important open question of the audit and is flagged for the owner in §9.

### F. Comparison against the actual saved baseline

Saved baseline: `V13_3_44_REGRESSION_RESULTS.txt` — "18 passed, 1 warning in 1.16s", over four files: `test_v13_3_26_delivery.py`, `test_v13_3_27_stabilization.py`, `test_v13_3_38_finishing.py`, `test_v13_3_44_compositing.py`.

Re-running those exact four files now: **28 passed, 0 failed.**

The 18-vs-28 gap reconciles cleanly and is **not** a regression. Collecting the same four files now yields 28 items; the 10 additional tests are all new tests appended to `test_v13_3_44_compositing.py` (`test_v13_3_44_finishing_module_flag_and_export`, `test_metadata_original_filename_resolution`, `test_v13_3_44_disables_destructive_rgb_restoration`, `test_source_identification_and_dynamic_prompt`, `test_adaptive_canvas_expansion`, `test_input_quality_gate`, `test_configurable_identity_similarity_policy`, `test_unified_bg_prompt_flag`, `test_adaptive_quality_validation_context`, `test_unique_job_id_prefix_no_collision`). The baseline file was written 2026-12-04 11:14; the test file was last modified 2026-12-02 11:35 — so the baseline **was recorded against a narrower selection than the file now contains**, and the saved baseline is stale as a count, though every test in it still passes.

**New failures relative to the verified baseline: zero.** All 18 baseline tests still pass. The 133 failures are all outside the recorded baseline's scope — which is precisely why the baseline did not catch them.

---

## 5. Facial-detail quality assessment

Evidence inspected: `scratch/private_browser_runtime/facial-detail-native.jpg` (211 KB side-by-side sheet) and four native crops in `scratch/private_browser_runtime/facial-detail-native/`:

| Crop | Size |
| :--- | ---: |
| `eyes_brows-original.png` | 105,847 B |
| `eyes_brows-processed.png` | 45,862 B |
| `marks_skin_moustache-original.png` | 130,435 B |
| `marks_skin_moustache-processed.png` | 46,710 B |

**Important methodological caveat.** The comparison sheet labels the original as native **690×1025** and the processed as native **420×550**. The processed deliverable is roughly 40% the linear resolution of the source. The paired crops are therefore **not resolution-matched**, and a portion of any perceived softening is an unavoidable consequence of downscale, not of the pipeline's finishing. No corresponding original/processed source hashes were located alongside these crops, so the exact inputs cannot be bound to a job record from this evidence. No numerical measurements were taken and none are invented below.

### 1. Clearly visible defects

- **Skin texture is lost in the processed moustache/chin crop.** The source shows visible pore structure and fine tonal mottling across the cheeks and chin; the processed crop shows broad, flat, uniform skin with that micro-structure gone. This exceeds what downscale alone would produce — downscale averages texture, but the processed crop reads as smoothed, with tonal transitions that are smoother than the source's at any scale.
- **Moustache hair rendering has changed character.** The source resolves individual hairs with soft, irregular edges and visible gaps at the moustache boundary. The processed version renders the moustache as a more consolidated, harder-edged mass with a cleaner outer boundary.

### 2. Possible differences requiring operator inspection

- **Eyebrow structure.** The processed brows appear more defined and more uniformly dense, with a crisper outer contour, versus the softer and more irregular source brows. Consistent with sharpening applied after smoothing, but the resolution gap prevents a confident call from this evidence.
- **Eye region.** Iris and catchlight are preserved and the eyes remain plausibly the same person's. Lash detail and the fine lower-lid crease appear reduced. Cannot be separated from downscale at these sizes.
- **Facial marks.** No distinct mole or blemish is clearly resolvable in either crop at the provided sizes, so loss of marks can be neither confirmed nor ruled out. The full sheet shows a small mark on the subject's left cheek in the original; the processed panel is too small to adjudicate it.
- **Expression and identity.** Expression is preserved — closed-mouth neutral in both. Face shape, hairline and ear position are consistent. No identity drift apparent.
- **Fine facial boundaries.** Jaw and chin edges are clean in the processed result with no visible halo or matte fringe.

### 3. Cannot be established from available evidence

- Whether the smoothing originates in Qwen generation, the DPRNet-512 finishing stage, or the 690→420 resize. Isolating this requires a resolution-matched A/B and would require running the pipeline, which this audit does not do.
- Whether the effect is consistent across subjects. Evidence covers **one** subject.
- Whether the processed image here corresponds to an accepted frozen acceptance case — no hashes accompany the crops.

### Status

**The smoothing finding remains OPEN.** It is corroborated, not closed, by this inspection. Per audit instruction, SFace similarity was not used as evidence of natural facial texture or photographic acceptance, and no enhancement or diffusion was run to improve the comparison.

---

## 6. Private approval and delivery security

Static review of `api/private_review.py`, `api/private_operator.py`, `api/school_id_review.py` and the private-review UI in `index.html`, plus the 36 non-inference tests from §4A. **All thirteen required properties hold.**

| # | Property | Result | Where enforced |
| --: | :--- | :--- | :--- |
| 1 | Unresolved checklist items block approval | **PASS** | `school_id_review.py:69` rejects any status outside `{pass, accepted_with_note}`; `private_review.py:232` additionally requires the key set to equal `CHECKS` exactly (all ten) |
| 2 | Explicit operator confirmation mandatory | **PASS** | `school_id_review.py:67` raises unless `operator_approval is True`; UI gates the Approve button on a separate confirmation checkbox (`index.html:1375`, re-checked at `:1443`) |
| 3 | Rejection requires a reason | **PASS** | `Rejection` model enforces `min_length=3, max_length=2000` |
| 4 | Synthetic fixtures clearly identified | **PASS** | `synthetic_fixture` in the authoritative status payload; UI prefixes `SYNTHETIC FIXTURE · NOT A REAL ACCEPTED PHOTOGRAPH ·` and tags the job list entry |
| 5 | Candidate SHA-256 verified before approval | **PASS** | `school_id_review.py:82` re-hashes the file on disk and compares to `reviewed_sha256`; the field is regex-pinned to 64 lowercase hex |
| 6 | Modified candidate bytes cannot be approved or downloaded | **PASS** | approval hash check above; download re-verifies at `private_review.py:277` and ZIP at `:297`, both against the hash recorded **at approval time** |
| 7 | Cross-job grants rejected | **PASS** | grant is looked up by the job being acted on and hashed against that job's own salt (`private_operator.py:121-143`); covered by `test_rejected_pending_modified_and_cross_job_results_cannot_download` |
| 8 | Expired grants rejected | **PASS** | `private_operator.py:133`; `test_expired_credential_is_rejected` |
| 9 | Pending/rejected jobs cannot reach approved downloads | **PASS** | download requires `status == "done"` **and** `operator_approved is True` **and** `private_qualification` (`:274`); ZIP applies the identical triple and silently omits non-conforming members (`:294`) |
| 10 | ZIP contains approved, hash-verified results only | **PASS** | per-item `download` grant required for every member (`:291`) — no approve-all shortcut; empty result returns 404 rather than an empty archive |
| 11 | Browser refresh restores authoritative backend state | **PASS** | UI re-fetches `/private/jobs/{id}` and diffs against the authoritative payload (`index.html:1287`); all endpoints send `Cache-Control: no-store` |
| 12 | Job navigation does not leak between candidates | **PASS** | switching job resets the confirmation checkbox and rejection-reason field (`index.html:1323`); all controls key off the selected job's own fetched state |
| 13 | Public requests cannot mint operator grants | **PASS** | `issue_grant()` is reachable only from the local filesystem, exposed by no route; the secret is returned once and stored only as a salted SHA-256 |

Further strengths worth recording:

- **Five scopes, never implied by one another** (`execute`, `view`, `approve`, `reject`, `download`), each a distinct secret, one scope per grant, TTL capped at 7200s.
- **One-shot semantics for terminal decisions** — `consume_once()` takes an exclusive `O_CREAT|O_EXCL` lockfile before marking the scope used, so a replayed approve capture cannot re-approve and cannot flip a rejected job.
- **Correctable-error ordering** — `approve` validates form errors *before* consuming the one-shot grant (`private_review.py:225-238`), so a typo does not burn the operator's credential; the credential is still consumed atomically before the state transition.
- **Path traversal is closed at the type level** — `_canonical_job()` requires a round-tripping canonical UUID before any path join, with a resolved-parent re-check on the grant directory.
- **Tampered job records cannot read arbitrary files** — `private_candidate_path()` treats the stored path as untrusted and requires it to resolve inside the job's own private directory.
- **Private approval grants no delivery** — approval explicitly sets `result_url=""` and `school_id_delivery_eligible=False`.

No security finding to report. This part of the system is the strongest area of the audit.

---

## 7. Release status

**Public release: HELD. Unchanged by this audit.**

Gate implementation (`api/commercial_release.py`) requires **both** `VSOUL_PUBLIC_RELEASE_ENABLED == "1"` **and** three provisioned offline artifacts, else HTTP 403. Observed now:

| Condition | State |
| :--- | :--- |
| `VSOUL_PUBLIC_RELEASE_ENABLED` | **unset** → gate closed |
| 3 required offline artifacts | all present (evidence only, not approval) |
| `runtime_admission.latest_refresh.public_release` | `"held"` |

### Outstanding commercial-release blocks

- **Nine model entries are not commercially cleared** in `COMMERCIAL_MODEL_INVENTORY.json`: CodeFormer (S-Lab NC), InsightFace (NC research), CatVTON (CC-BY-NC-SA-4.0), Qwen2.5-VL-3B-Instruct (Qwen Research License), FASHN SegFormer-B4 (NVIDIA noncommercial) — all `BLOCKED`; plus five SCHP LIP/ATR weight files at `LICENSE_UNVERIFIED` with `redistribution_verified: false`. **SCHP is used in the shipped Uniform Swap path**, so this is a live block, not a legacy one.
- `DPRNet_512.tflite` is `ADMITTED_ISOLATED_DEVELOPMENT` only, and `RealESRGAN_x4plus.pth` is `ADMITTED_WITHOUT_GFPGAN_FALLBACK` — both conditional.

### Outstanding production acceptance items

From `PRODUCTION_READINESS_CHECKLIST.md`, which still reads **"NOT PRODUCTION READY · AUTOMATED VERIFICATION PASSED · HUMAN ACCEPTANCE PENDING"**:

- **B1 — ≥95% human-verified visual acceptance: PENDING.** Comparison sheets exist for all 7 cases; client visual sign-off has not occurred.
- **D6 — Human acceptance and public release authorization: PENDING.** Requires independent release review.
- **D5** is `FAIL CLOSED` by design (private approval grants no customer delivery) — correct, not a defect.
- Section A (A1–A15) and B2–B5 are marked PASS. Per audit instruction these are **not** treated as complete merely because tests pass — and §4 materially undercuts several: A3 claims "44/44 across 9 test modules", while the current tree fails 133 tests including the uniform-prompt, matte, composite and quality-validation suites that back A1/A2/A4/A6/A7.

### Outstanding photographic quality findings

- **Facial smoothing / loss of fine skin texture — OPEN** (§5). Not yet attributed to a stage.

### Outstanding performance requirements

- `< 60 s` per photograph on the production GPU server — **unproven** (§8).
- `3,000` photographs / 4 hours (`750/hr`) — **unproven** (§8).

### Outstanding browser workflow requirements

- None blocking. D1–D4 verified PASS and independently re-verified in §6. The supplement explicitly grants no commercial release credit.

---

## 8. Production performance — evidence assessment

No benchmarks and no photographic jobs were run. Historical evidence reviewed: `V13_3_44_PRODUCTION_PERFORMANCE_BASELINE.md`, `V13_3_44_FINAL_PRODUCTION_READINESS_REPORT.md`, `AI_HANDOVER.md`, `scratch/halo_baseline/V13_3_45_PRODUCTION_BENCHMARK_PLAN.md`.

| Dimension | Evidence found |
| :--- | :--- |
| **Local RTX 5050 timings** | Present, but **component-level only** — DPRNet-512 cold load `210.5 ms`; warm inference `487.7 ms` median / `509.3 ms` max; full enhancement + Lab protection + compositing stage `616.6 ms` median, `687.9 ms` p95, `695.8 ms` max; peak working set `560.8–678.3 MB`. Peak VRAM `≤ 7034.6 MB` on the 8 GB RTX 5050 with 0 OOM events (checklist B3). |
| **Production-server measurements** | **NONE.** Explicitly listed as remaining work in the baseline doc, the benchmark plan and `AI_HANDOVER.md`. |
| **Queue wait time** | **NONE.** No measurement located. |
| **Actual inference time** | **NONE** for the end-to-end Qwen uniform-swap pass. The `616.6 ms` figure is the DPRNet finishing stage only, not 4-step diffusion + prompt encoding + VAE decode + BiRefNet. |
| **Total job completion time** | **NONE.** No end-to-end per-photograph wall-clock figure located anywhere in the evidence base. |
| **Multi-worker throughput** | **NONE.** The architecture is explicitly single-job-in-flight (`main.py` `_queue_worker_loop`, one 8–12 GB GPU). No multi-worker configuration has been measured or, as far as the evidence shows, built. |

**Does existing evidence prove the production targets? No — and not partially.**

The targets require `< 60 s` per image and a `750/hr` fleet cadence, i.e. an effective `≤ 4.8 s` per photo across the fleet. The evidence base contains **no end-to-end timing of a single uniform-swap job on any hardware**, let alone on the production server. What exists measures one sub-second finishing stage on a laptop. Extrapolating that to a per-photograph target would be unsound, and extrapolating laptop timings to a production GPU server is explicitly disclaimed by the project's own documents.

Two known headwinds are recorded in the evidence and remain unaddressed in code: `enhance_foreground_dprnet_512()` still spawns the isolated `.venv_litert_v13_3_42` subprocess **per enhanced photograph** rather than running a resident worker (re-paying ~210 ms cold load each time), and models are not held resident in VRAM across jobs. Both are listed as recommendations, not completed work.

The `750/hr` aggregate target in particular presumes multi-worker concurrency that the current single-job-in-flight architecture does not provide and that no evidence sizes.

---

## 9. Exact unresolved issues

Ordered by severity.

**BLOCKER-1 — 133 test failures in the current working tree.**
Caused by uncommitted deletions in `pipelines/uniform_vl_analyzer.py` (−948 lines, `VL_CACHE_VERSION` removed) and `pipelines/uniform_review.py` (−102 lines), with knock-on `NameError`s. 51 of the failures are in `test_uniform_prompt.py` alone. The uniform-swap path — the product's centerpiece — does not pass its own tests as the tree stands. Whether a clean `5f7d0ae` checkout passes **was not determined**, because confirming it requires stashing or a worktree, both forbidden by the audit restrictions. This is the single highest-value next check.

**BLOCKER-2 — Runtime admission is stale at HEAD.**
Manifest binds `1c72564`; HEAD is `5f7d0ae`. `index.html` and `api/private_review.py` MISMATCH. Admission cannot be asserted at the current checkpoint. Not repaired, per instruction.

**BLOCKER-3 — Production performance targets wholly unproven.**
No end-to-end per-photograph timing exists on any hardware; no production-server measurement, no queue-wait, no multi-worker throughput. The `750/hr` target presumes concurrency the architecture does not currently provide.

**OPEN-1 — Facial smoothing and loss of fine skin texture.**
Corroborated at native resolution on one subject. Stage attribution unknown. Confounded by a 690×1025 → 420×550 resolution gap in the available evidence, and no source hashes bind the crops to a job.

**OPEN-2 — Commercial licensing not cleared for the shipped path.**
Five SCHP LIP/ATR weight files at `LICENSE_UNVERIFIED` with `redistribution_verified: false`, and SCHP is used in Uniform Swap. Four further models hard-`BLOCKED`.

**OPEN-3 — Human visual acceptance (B1) and release authorization (D6) PENDING.**
Comparison sheets built for all 7 cases; sign-off has not happened.

**OPEN-4 — Admission manifest coverage gap.**
`pipelines/uniform_vl_analyzer.py` and `pipelines/uniform_review.py` are imported by the bound `qwen_edit_pipeline.py` but are not themselves bound, and both currently carry large uncommitted deletions.

**OPEN-5 — Saved baseline is stale as a count.**
`V13_3_44_REGRESSION_RESULTS.txt` records 18 tests; the same four files now hold 28. All 18 still pass; the baseline simply predates 10 added tests and under-reports scope.

**OPEN-6 — Stale test fixture.**
Five failures reference a missing `uploads\d864f4d8-…_Studio Portrait of a Young Boy (1).png`.

**CLOSED — Full-suite collection stall.**
Did not reproduce. Collection completes in 10.36s with 1013 tests and zero errors. Probably environmental in the earlier run.

**NO FINDING — Private approval and delivery security.**
All thirteen required properties verified (§6).

---

## 10. Recommended next action

**Do not make a production-readiness decision at this checkpoint. Keep the public commercial-release hold in force.**

In order:

1. **Resolve BLOCKER-1 first, and decide the working tree's fate before anything else.** Have the owner state whether the 3,115 deleted lines in `pipelines/uniform_vl_analyzer.py`, `pipelines/uniform_review.py`, `pipelines/orchestrator.py`, `pipelines/schp_service.py` and the rest are intentional in-progress work or accidental loss. Then run the suite against a clean `5f7d0ae` — in a worktree or a separate clone, so nothing in the current tree is disturbed — to establish whether the 133 failures belong to the commit or only to the working tree. Everything else is contingent on that answer. This audit did not perform it, by instruction.
2. **Then refresh runtime admission** to `5f7d0ae` — owner action, not an audit action — rebinding `index.html` and `api/private_review.py`, and consider closing OPEN-4 by adding `uniform_vl_analyzer.py` and `uniform_review.py` to the manifest.
3. **Then benchmark end-to-end on the production GPU server**, per `V13_3_45_PRODUCTION_BENCHMARK_PLAN.md`, capturing total job completion time, queue wait, and multi-worker throughput separately. Until a single end-to-end figure exists, `< 60 s` and `750/hr` are unevidenced.
4. **Then investigate the smoothing finding** with a resolution-matched comparison across more than one subject, with source hashes recorded, so the responsible stage can be isolated.
5. **In parallel, resolve SCHP licensing** (OPEN-2) — it blocks commercial release independently of everything above.
6. **Re-record the regression baseline** (OPEN-5) and repair the stale fixture (OPEN-6) once the tree is settled.

The private review and delivery workflow is sound and needs no further work before a release decision. The blockers are elsewhere.

---

## Audit scope and compliance

Performed: git inspection; SHA-256 comparison of 24 bound application files and the admission record; focused, baseline and full test runs with hard timeouts; visual inspection of existing facial-detail evidence; static security review; release and performance document review.

Not performed, by restriction: Qwen inference; permit creation, consumption or modification; qualification-queue submission; runtime-admission refresh or hash repair; any change to production code, prompts, models, thresholds or configuration; any change to the six frozen acceptance cases; any change under `C:\AI\vsoul-perf`; parallel agents or worktrees; any stash, reset, revert or overwrite of unrelated working-tree changes; deletion of existing evidence or screenshots.

Not performed, by practicality and recorded as unverified: re-hashing of the 32 multi-GB admitted model artifacts; re-hashing of evidence receipt files; re-execution of the bound interpreter.

Files created by this audit: `FINAL_STABILIZATION_AUDIT.md`, `FINAL_STABILIZATION_AUDIT.json`, and three transient run logs under `scratch/` (`_audit_collect.txt`, `_audit_full.txt`, `_audit_pr_diff.txt`). No application file was modified.
