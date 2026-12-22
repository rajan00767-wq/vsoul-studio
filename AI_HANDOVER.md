# VSoul Studio | Local desktop handover | 2026-12-22

**Resume here.** This checkpoint supersedes the earlier status and next-step notes below. The local Windows app is ready for testing. No public deployment or commercial release was performed.

## Which copy to use

On the development machine, the session workspace is two directories above this checkout. Its name is `resume-the-interrupted-vsoul-studio-development`.

All paths below are relative to that session workspace unless stated otherwise.

- **Git source** is in `work/source-push` on [v13.3-local-enhance](https://github.com/rajan00767-wq/vsoul-studio/tree/v13.3-local-enhance). Use this checkout for new commits. It contains Enhance, Uniform Swap and Bulk. No merge to main or stabilization occurred.
- **Running desktop** uses `work/local50/desk.py` and `index.html`. Editing the Git checkout alone does not update the running app. Preserve each build's own `local.json`. The launcher, line endings and Valkey inventory location differ. Both 103-file source manifests verified at handover. The Git checkout uses `config/desktop_valkey.json` and a checkout-relative virtual environment. Weights, offline packages, broker binaries, uploads and generated images are provisioned separately.
- **Original checkout** is `C:\AI\vsoul-studio` on `v13.3-production-stabilization`. Its local HEAD and tag `vsoul-local-acceptance-session166` are `14e45650665bb071b85798865cd96d2a285d45b4`. It contains unrelated uncommitted work. Preserve it and the frozen evidence. Do not reset, clean or bulk-stage this checkout.

## Git history cleanup

The rewrite removed 40 paths covering 21 test images and 19 generated artifacts, totaling 55 historical file versions. All 304 commit snapshots were checked against the originals. Every retained file, including application code and handovers, matched byte for byte.

| Checkpoint | Commit after cleanup |
|---|---|
| Desktop pipeline | `a8a2be9f83c61f5aa05b44c40fae5ad62e604811` |
| First desktop handover | `503e29231ef194e6e2191ff4b8418f67cfb3fa0b` |
| Local Enhance cleanup, before this documentation update | `317846e841912e490eb8897e0334a37ea00286ed` |
| v13.3-production-stabilization | `9635890305a7478f53cbd250e2d248f3c9c8c52d` |
| v13.2-uniform-swap-stabilization | `3f41f691bc593bc2fa3a7af5032255b9219d3df6` |

Remote verification confirmed the three rewritten branches and four tags (`config-H-checkpoint`, `phase-1`, `v13.3-bugfix-stable`, `v13.3-local-stable`). The `main` branch stayed at `72ba926aa4857edc349e6b31f0c14db2e3f1d8ef`. Run `git log -1 --oneline` in `work/source-push` for the current tip.

The original checkout and frozen Session 166 tag retain pre-cleanup history. Do not push or merge that history back into GitHub. Preserve any local changes separately and use a fresh clone or the synchronized source checkout for new work.

## Resume locally

1. Check `http://127.0.0.1:8715/health` and `/api/health`. At handover the app was ready, local only, with private review off. If stopped, run `& .\outputs\local-test\Start-Studio.ps1` from the session workspace. This starts the provisioned desktop and its local Valkey queue. Open `http://127.0.0.1:8715/`.
2. Verify `enhance_delight=0.75`, `studio_delight=0.5`, `enhance_raw=true`, `enhance_skin_finish=false`, `private_review=false` and `public=false`. Enhance, Uniform Swap and Bulk should be ready. Offline Enhance is disabled. Do not start a second server on the same port.
3. For code changes, compare the two copies first. Stage and test changes outside the running directory, update affected SHA-256 entries, then restart only when idle. Session download URLs can expire on restart. Keep private review off and retain the separate release and identity holds. The last one-pass GPU request was completed.

## Integrated pipeline

- **Single Enhance** runs camera preparation in `enhance_body.py`, Qwen VL lighting analysis and one four-step Qwen Image Edit pass with Studio DeLight 75% and Lightning. The prompt includes the selected hue, hex and RGB. Preserve native 672 × 880 Qwen framing and detail. No skin finish, texture recovery or recropping. Resize only for 2× or 4×.
- **Background** runs through `local_enhance.py` and BiRefNet. For solid colors, `refine_hair_gaps` removes residual backdrop between curls and `recover_strands` restores thin dark hair against a saturated blue raw backdrop. Composite onto the selected RGB after scaling. Preserve soft edge coverage. Transparent export has its own alpha path.
- **Uniform Swap and Bulk** retain their 50% DeLight paths and existing finishing behavior. The Git commit includes the original UI, upload and queue handling, uniform submission, Qwen integration, compositor and delivery. The 75% adapter and strand recovery are exclusive to single Enhance. Local eligible jobs bypass private post-review. This does not clear production or diagnostic holds.

## Last verified result and remaining work

The fresh integrated Enhance pass took 157.6 seconds. Raw Qwen gave median `#0C81C7` in the top corners. The exported `#047EF6` matched all 48,420 sampled open-background pixels and 991/1,009 curl-gap samples. The center face region was unchanged and the full export matched the refined CPU trial pixel for pixel. The source-only checkout passed CPU regression checks with saved data and a temporary broker. The live desktop ran the GPU test.

1. Review faint flyaways and edge transparency on other authorized photos and backdrop colors. Hair-edge recovery is tuned for saturated blue. Raw Qwen still misses exact RGB, so keep final compositing. Validate the transparent path separately.
2. Check skin smoothness, harsh sunlight and eye or neck shadows across more inputs. The latest GPU check covered one Enhance image. Uniform Swap and Bulk were not newly GPU-tested in that run. Keep the current fit and settings as the comparison baseline.
3. Local performance remains above the historical 60 s/image target. Production timing, identity and head-pose calibration and commercial release clearance remain separate work. Keep the 0.95 SFace threshold where applicable. Keep `ribbon_blouse` on `IDENTITY_VALIDATION_HOLD`. Historical pending candidates remain pending. No automatic approval, delivery or deployment.

## Recovery

Keep these backups private and outside Git. Paths start at the session workspace.

| Local path | Contents |
|---|---|
| `backups/clean-history.bundle` | Verified post-cleanup history for all eight refs, through the cleanup checkpoint above |
| `backups/pre-history-cleanup.bundle` | Verified original history for all eight refs, including removed data. Inspect only in an isolated checkout |
| `backups/history-map.json` | Old and new commit, branch and tag IDs plus removed paths and blob IDs |
| `backups/git-test-artifacts-dac6609.zip` | The 40 removed files and their SHA-256 manifest. The filename uses the original handover ID |

For image-dependent tests on a new checkout, restore only the authorized `test_dataset/` files from the artifact ZIP into the ignored fixture directories. Keep the tracked README. The desktop app runs without these fixtures.

The earlier desktop backup is in `backups/vsoul-pre-push/`. `stabilization.bundle` contains the original committed history and frozen tag. `workspace.zip` contains 831 verified files including uncommitted work, desktop source and private test artifacts. `SHA256.json` is inside the ZIP. `cleanup.json` lists the 159 verified test files removed. Keep this backup local.

To inspect the last comparison without inference, extract only `outputs/local-test/enhance-strand75/` from `backups/vsoul-pre-push/workspace.zip` to a separate folder. It contains `raw.png`, `result.png`, the enlarged hair comparisons and `check.json`. The CPU trial is under `outputs/local-test/enhance-blue75/hair-cpu/`. Earlier test links may no longer work. Avoid restoring over the live build.

---

## Historical handover follows

# VSoul Studio — AI Handover (V13.3.44)

## Validated Functionality
- **Uniform Swap**: `Qwen Image Edit 2511 GGUF` (`512/384`, 4-step Lightning, Euler, seed `42`, true CFG `1.0`), `rgb_identity_restoration="off"`, `latent_identity_lock="off"`, dynamic uniform/source identification, conditional `BORDER_CONSTANT` canvas expansion, strict pre-inference input quality gate (`assess_input_quality_gate()`), and context-aware adaptive validation (`evaluate_adaptive_quality()`).
- **Shared Finishing (`pipelines/v13_3_44_finishing.py`)**: Single-pass premultiplied `INTER_LANCZOS4` resampling, quantized `uint8` alpha shared across transparent and opaque exports (`384 × 480 @ 240 DPI`), `0/9` `white_master.png` fallback, and conditional `DPRNet_512.tflite` (`gain=1.0`, `ls=0.25/0.50`, `Lab chroma_blend=0.15`, `sigma=5.0`).
- **Enhance & Bulk Commercial Enforcement**: `CodeFormer` (`S-Lab License 1.0`) and `InsightFace` (`buffalo_l`, non-commercial) are blocked at runtime by their individual model loaders.

## Commercially Admitted vs Blocked Models
- **Admitted**: `Qwen-Image-Edit-2511-Q4_K_M.gguf` (Apache-2.0), `BiRefNet HR` (MIT), `DPRNet_512.tflite` (BSD-2-Clause, isolated LiteRT CPU runtime), `RealESRGAN_x4plus.pth` (BSD-3-Clause, without GFPGAN fallback).
- **Blocked**: `CodeFormer` (S-Lab License 1.0), `InsightFace buffalo_l / inswapper_128.onnx` (Non-Commercial Research Only).

## Remaining Limitations & Production Readiness
- **Customer license-key enforcement**: `NOT_IMPLEMENTED`.
- **Production GPU server benchmarking**: `< 60 s` per uniform-swap photograph and `3,000` photographs in 4 hours (`750/hr`) remain to be benchmarked on the production GPU server (local laptop is RTX 5050).
- **Production defaults**: Feature flags (`VSOUL_V13_3_44_FINISHING_ENABLED`, `VSOUL_DPRNET_ENHANCEMENT_ENABLED`, `VSOUL_UNIFIED_BG_PROMPT_ENABLED`, `VSOUL_CACHED_TEST_FIXTURES_ENABLED`) remain `"0"` by default until production server sign-off.

## Phase 2F Final Handover Summary (`2026-12-02`)
- **Checkpoints**: Phase 1 (`cabc8b7`), Phase 2B.2 (`eaf62d2`), Phase 2C (`b96fd41`), Phase 2D (`f3fc539`), Phase 2E (`85d17e5`).
- **Feature Flags (all `"0"` by default)**: `VSOUL_PHASE2_PLANNER_ENABLED`, `VSOUL_PHASE2B_LIGHTING_ENABLED`, `VSOUL_PHASE2C_POSE_ENABLED`, `VSOUL_PHASE2D_GAZE_ENABLED`, `VSOUL_PHASE2E_RECONSTRUCTION_ENABLED`.
- **Supported Capabilities**:
  - Commercial-safe YuNet + SFace (`0.75` cosine gate) + MediaPipe Face Landmarker (`478` landmarks, `Apache 2.0`, `APPROVED_CPU_DEV`).
  - Deterministic canvas-expanded roll correction (`<= 2°` residual), facial white-patch protection (`0.00%` defect rate), outer-ear/neck `face_neck_guard`, `extract_uniform_garment_only()`, `build_phase2_uniform_fit_plan()`, `route_shared_phase2_operation()`, and Windows-safe `os.replace()`.
- **Experimental / Deferred**: Severe directional sunlight removal, generative yaw/pitch/gaze correction, and missing-region reconstruction.
- **Unresolved Blocker**: Faint horizontal white collar band on white-shirt-on-white-background Uniform Swap (`phase2c31_78990_navy_tie_qwen_enhanced.png`); operator review remains mandatory.
- **Release Decision**: `CONTROLLED_PILOT_READY` (explicit operator approval & approved-only ZIP delivery enforced; production GPU benchmarking for `< 60s/photo` / `750 photos/hr` remains a separate deployment gate).

## Frozen Halo & Background Separation Configuration (`2026-12-03`)
- **Active Path**: `VSOUL_PHASE2_PLANNER_ENABLED=1` bypasses legacy strict border correction (`c9b9a90`) and routes directly to BiRefNet `_normalize_qwen_raw_background()` with jawline-tightened `face_mask` (`df7b0f4`), eliminating `#6DBEE7` halos, rectangular patches, and braid-to-neck gap residue.
- **Verified Mandarin Collar**: `build_qwen_uniform_prompt("MANDARIN")` (`b542da3`) + `UniformSwapConfig.collar_type` (`f4f9c60`) produced `SFace=0.830`, `white_patch=0.00%`, `0` `#6DBEE7` pixels in `halo_diag_19590`.
- **Remaining Acceptance Items**: Natural facial texture (excessive smoothing) and insufficient headroom remain open for the next refinement cycle.
