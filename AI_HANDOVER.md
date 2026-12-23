# VSoul Studio | Local desktop handover | 2026-12-23

**Resume here.** This checkpoint supersedes the earlier status and next-step notes below. The local Windows app is ready for testing. No public deployment or commercial release was performed.

## Current desktop checkpoint | 2026-12-23

Continue on `v13.3-local-enhance` in `work/source-push`. The running Windows desktop uses `work/local50` at `http://127.0.0.1:8715`. The two builds have separate source manifests. The desktop was restarted after the Bulk hair fix. Private review and public release remain off. No deployment was performed. The test results below belong to the local desktop build.

### Generation and finishing

- Keep four Lightning steps, seed 42 and the existing model settings. Uniform Swap and Bulk use Studio DeLight 50%. Single Enhance uses 75%, preserves the raw framing and skips skin finishing. Bulk retains its own 600 × 800 framing and CPU finishing.
- Uniform Swap now crops transparent padding before white matting, preserves garment aspect ratio and describes visible clothing in the prompt. Keep the positive prompt conditioned on both images and the negative prompt text-only, with guidance 1.15. The standing collar and navy vest replaced the denim jacket on the outdoor test photo. The badge can fall outside the crop.
- Uniform Swap names the selected color explicitly. For `#047EF6`, the raw median in the sampled corners improved from `#A8D2EC` to `#0372C0`. Keep CPU compositing for exact color. The raw generation can still differ from the selection.
- Uniform Swap applies Enhance's curl cleanup and strand recovery with additional handling for pale blue. Bulk now uses the same method plus a local check for darker backdrop patches among curls. Bulk calculates the crop from the original foreground so recovered flyaways do not shift framing. Transparent exports bypass the new solid-color correction.

### Performance and validation

All three direct workflows verify all 41 model files on every job using up to three concurrent reads. Mean Uniform Swap verification time fell from 19.63 to 9.75 seconds across two runs per mode. The encoder keeps full hidden states while limiting unused token predictions and skipping the generation cache. Direct jobs avoid redundant embedding writes, drop the bound pipeline reference before VAE decode and reuse the unchanged native PNG for the raw copy. Selected exports use faster lossless PNG compression.

One local GPU pass per workflow used the same outdoor photo and blue background. Times are elapsed seconds per photo, including queue polling. The last Bulk row is a separate one-photo run after the masking change.

| Workflow | Previous | New | Result |
|---|---:|---:|---|
| Uniform Swap 50% | 235.8 | 222.7 | 600 × 800, pixel-identical to the previous export |
| Enhance 75% | 749.9 | 242.1 | 672 × 880, pixel-identical to the previous export |
| Bulk 50% before mask change | No matching baseline | 258.9 | 600 × 800, pale blue visible in curls |
| Bulk 50% after mask change | 258.9 | 144.4 | 600 × 800, all 115,735 fully background pixels matched `#047EF6` |

The left and right curl samples went from 950 and 461 pale pixels to 0 and 2 respectively. Fine strands remained visible. The fresh Bulk raw image differed from the earlier generation and the crop shifted by about one pixel. The saved CPU replay isolated the mask change and preserved the sampled face and jacket. Do not attribute the entire timing difference to masking. Generation times vary with machine load and cache state.

The final desktop CPU suite passed 28/28 with zero CUDA initialization calls. The saved Enhance replay had 25 boundary pixels differing by at most one level and no protected face differences. Both local source manifests verified 104/104 files. See `tests/desktop_cpu/README.md` for the isolated runner.

Private comparisons remain outside Git under the session workspace's `outputs/` in `desktop-pair-01`, `uniform-color-04`, `performance-05`, `bulk-hair-06` and `bulk-live-07`. Keep photos, model weights, job files, logs and backups local.

Next, benchmark repeated cold and warm runs and multi-photo Bulk throughput with authorization. Check light hair, accessories, different backgrounds and badge visibility on additional authorized inputs. Keep the existing settings until those comparisons are available.

## Local cleanup and next session

### Evidence ZIP cleanup, round 2 | 2026-12-23

**36 evidence ZIPs remain** in `C:\AI\vsoul-studio\outputs\production_acceptance\`. The 24 remaining review cases and 12 protected archives matched their original hashes, sizes and modification times. Keep them in place. The session workspace contains the per-archive assessment in `evidence-backup-review/decisions.csv`.

The private backup `backups/evidence-zip-cleanup-round2/` (`../../backups/evidence-zip-cleanup-round2/` from `work/source-push`) holds three ZIPs totaling 64.19 MiB. Its `files/` tree mirrors `outputs/` on the same drive.

- `V13_3_25_PHOTOGRAPHIC_QUALITY_EVIDENCE.zip`
- `V13_3_26_QUALITY_EVIDENCE.zip`
- `V13_3_27_PHOTOGRAPHIC_EVIDENCE.zip`

All queues were idle and exclusive access checks passed before the move. All 193 members had exact matches in retained outputs or local backups. All three archived ZIPs passed SHA-256 and ZIP integrity checks. See `manifest.csv` and `RESTORE.txt` in the backup before restoring.

All 20 isolated CPU regression tests passed with zero CUDA initialization calls. Enhance replay differed by 25 pixels, the existing tolerance limit. See `desktop-tests.log` in the backup.

### Evidence ZIP cleanup, round 1 | 2026-12-23

Four historical ZIPs (50.04 MiB) moved from `C:\AI\vsoul-studio\outputs\production_acceptance\` to the private session backup `backups/evidence-zip-cleanup/` (`../../backups/evidence-zip-cleanup/` from `work/source-push`). They cover V13.3.13 configurations G and H and the V13.3.43 and V13.3.44 photographic evidence. The move stayed on the same drive.

- All queues were idle and exclusive file access succeeded before the move. All four backups passed SHA-256 and ZIP integrity checks. All 329 standalone matches were verified. The other 39 ZIPs retained their hashes, sizes and modification times. Round 2 above subsequently archived three of those 39. See `backups/evidence-zip-audit/decisions.csv` for dependencies and review notes.
- All 20 CPU regression tests passed with zero CUDA initializations. Enhance replay differed by 25 pixels, the existing tolerance limit. The backup contains `desktop-tests.log`, `manifest.csv` and `RESTORE.txt`. Its `files/` tree mirrors `outputs/`. Restore only to vacant paths while idle and verify hashes before and after copying.

### Outputs and legacy lab cleanup | 2026-12-23

After both follow-up moves, `C:\AI\vsoul-studio\outputs\` contained **64,629 files**. The counts below are snapshots. Python may regenerate bytecode during later use.

- `backups/outputs-cleanup-round2/` holds 214 files (198 duplicate regression images, 10 obsolete generation candidates and 6 logs) plus 7,360 bytecode files. All 7,360 retained sources compiled in memory. All 7,574 archived files (233.97 MiB) and the retained counterparts passed SHA-256 checks. All 65,087 remaining files matched the inventory. Three original checkout checks passed and all 95 Session 166 frozen files matched the tag.
- `backups/legacy-lab-cleanup/` holds 458 files (147.75 MiB) from `production_acceptance/v13_3_20_lab/`, comprising 450 files from the pip-only `venv/`, two partial downloads and six logs. All 458 hashes matched. The remaining 64,629 files matched the expected paths, sizes and modification times.
- Before each move the queues were idle and the selected files passed exclusive-access checks. After each move both desktop source manifests passed (103 files each), and all 20 CPU tests passed with zero CUDA initialization calls. Enhance replay differed at 25 pixels, the existing tolerance limit. These checks did not exercise live GPU generation.

Keep `v13_3_20_lab/runtime/` (44,791 files, 9.20 GiB) and `upstream/` in place. The desktop uses isolated dependencies, but historical GPU scripts load DLLs from the runtime and commercial remediation tests use the upstream checkout.

Both archives are private and relative to the session workspace (`../../backups/` from `work/source-push`). Each has `files/` mirroring the outputs tree, `manifest.csv`, `RESTORE.txt` and `desktop-tests.log`. Restore only to vacant paths while idle and verify hashes. These same-drive moves reclaimed no disk space. See `backups/outputs-cleanup-round2/production-folders.csv` for the audit before the lab cleanup.

### Outputs cleanup in the original checkout | 2026-12-23

The private archive at `backups/outputs-cleanup/files/` in the session workspace mirrors `C:\AI\vsoul-studio\outputs\`. From `work/source-push`, use `../../backups/outputs-cleanup/`. Both locations are on the same drive, so the move did not free disk space.

- All four queues were empty and all 3,728 files passed exclusive-access checks. The archive contains 3,597 files from 39 completed test cases, 51 diagnostics, 14 server logs and 66 duplicate images (1.41 GiB total).
- SHA-256 checks passed for every archived file and all 66 retained matching images. All 72,661 remaining files matched the audit by path, size and modification time. The original inventory is in `backups/outputs-audit-20261223/`.
- All 95 frozen files matched the Session 166 tag. Both `source-push` and `local50` passed their respective 103-file source checks. Three original checkout checks and all 20 desktop CPU tests passed with zero CUDA initializations. Enhance replay differed at 25 pixels, the allowed limit, with no differences in the protected facial region.
- See `outputs-cleanup-verify.log`, `manifest.json` and `RESTORE.txt` in the archive. If historical tests need these files, wait for idle workers, check hashes and restore only to vacant paths. Keep the archive outside Git.

### Scratch cleanup in the original checkout

Backup paths below are relative to the session workspace, two directories above `work/source-push`. Keep these private backups outside Git.

- `backups/scratch-session-archive/scratch/` mirrors `C:\AI\vsoul-studio\scratch\`. It contains `session102/B`, `session103/B`, `session104/B` and the six logs from `session122` and `session129`. All 22 archived files (20.04 GiB) passed SHA-256 verification. The 16 build files matched their corresponding `A` copies, which remain in place. The move stayed on C: and freed little disk space.
- Before repeating an A/B build comparison, read `backups/scratch-session-archive/RESTORE.txt` and copy the relevant `B` folder back to its original path only if vacant. Verify against `manifest.json` in the same backup directory.
- `backups/scratch-log-cleanup/logs/` holds 144 earlier top-level scratch logs. The 63 cleared bytecode files can be regenerated from their retained Python sources. See `backups/scratch-log-cleanup/manifest.json` and `session-review.csv` for the cleanup record and the earlier 88-session audit. The audit predates the five folder moves.

Leave shared model files, provisioning caches and portrait evidence in place. Three historical review directories in `session157_dev` were inaccessible. No application restart, GPU run or deployment accompanied these moves.

Continue in `work/source-push` on `v13.3-local-enhance`. The Phase 2.2 application changes were in `56bf600`. Commit `241caa57d8d76d21c5ec2fda201d90d36d98dc5c` recorded the first Markdown cleanup. The subsequent workspace cleanup was local only. The live desktop still uses `work/local50` and does not include the Phase 2.2 fixes.

### Documentation layout and overnight archive

On `v13.3-local-enhance` the three root Markdown files are `README.md`, `CLAUDE.md` and this handover. Read [development instructions](docs/AGENTS.md) explicitly when working outside `docs/` because tools may only discover instructions in ancestor directories. See the [model license registry](docs/MODEL_LICENSE_REGISTRY.md) and [historical reports](docs/reports/). Older reports and recovery manifests describe paths at the time of capture.

The separate original checkout at `C:\AI\vsoul-studio` had ten historical files, six completed overnight runs and two completed smoke tests moved to `backups/overnight-cleanup/files/` in the session workspace. Restore from the same relative path after checking `manifest.json`. Four smoke-test folders without summaries remain in place. The scratch audit is in `backups/overnight-cleanup/`. The overnight archive preceded the separate scratch cleanup above. Shared models, prior evidence and inaccessible review directories need separate review before cleanup.

All 10,494 archived files passed SHA-256 verification. Both reporting checks passed in the original checkout. All 20 desktop CPU tests passed again after the documentation move with zero CUDA initialization calls. The logs are in `backups/overnight-cleanup/`. Historical evidence builders now collect reports from `docs/reports/`. For old packages, copy the relevant archived Markdown there in an isolated checkout first. In particular, the prior cleanup archived all V13.3.36 and V13.3.40 reports. Source-only ZIP checks can also flag the two intentionally ignored CSV outputs, `TEST_RESULTS.csv` and `FRESH_INFERENCE_BENCHMARK.csv`. Keep them out of Git.

### Original checkout and local log cleanup

After commit `b7b47f2`, 135 files were archived locally from `C:\AI\vsoul-studio`. They included 65 one-off scripts, 58 logs, seven debug and comparison images, four ZIP packages and one analysis file. All 135 backup hashes matched. Both reporting tests passed in the original checkout. Session 166's 95 frozen files and its tag were unchanged. The earlier 20-test desktop run covered the Markdown cleanup. The later overnight archive and documentation checks are recorded above.

- `backups/original-root-cleanup/files/` mirrors the original root. Read `RESTORE.txt` and verify against `manifest.json`. Restore `scratch_seam_y907.png` and `scratch_seam_y991.png` only when reproducing the optional real-image seam check. Some historical evidence manifests refer to the archived images and packages.
- `backups/local-log-cleanup/` holds 25 additional files in `vsoul-studio/`, `local50/` and `source-push/`. These are four empty startup logs, 20 older desktop logs and an ignored uniform-swap ZIP. All 25 hashes and both 103-file application manifests verified. Use `manifest.json` to restore individual files only to vacant paths. The original handover before this update is saved separately as `original-handover-before.md`.
- Keep both backups private under the session workspace. The original checkout retains its local changes. Do not commit its deletions or copy its history into the active branch. No desktop restart, GPU run or deployment accompanied this cleanup.

### Project Markdown cleanup

The earlier Markdown cleanup archived 219 files. Commit `b7b47f2` removed 58 historical reports, plans and audits from `work/source-push`. The other 161 removals are local to `C:\AI\vsoul-studio` on `v13.3-production-stabilization`. Leave that checkout's unrelated changes intact. The application, required packaging documents, license records and regression tests remain in place.

The private backup is `backups/project-markdown-cleanup/` under the session workspace. Its `source-push/` and `vsoul-studio/` folders mirror the two checkouts. Follow `RESTORE.txt` and verify individual files against `manifest.json`. All 219 SHA-256 hashes matched. Some original files were untracked, so retain this backup outside Git.

After the workspace and Markdown cleanups, all 20 desktop CPU checks passed with the saved archive and installed adapters. The log is `backups/project-markdown-cleanup/markdown-verify.log`. Both reporting tests passed in each checkout. The Session 166 tag and 95 frozen files matched, and both 103-file source manifests verified. No CUDA initialization or deployment occurred.

### Earlier workspace archive

The private backup is `backups/local-archive/` under the session workspace. It mirrors the old `work/` and `outputs/` paths. The move archived 17,762 regular files, including earlier experiments, outputs, logs, staging builds and Git history workspaces. All 21,528 entries matched the inventory after the move. File checks used Windows file IDs, sizes and modification times. Both 103-file source manifests and the Valkey inventory passed SHA-256 verification. The move stayed on the same drive. Some archived models share hard links with live files. Never edit those copies in place.

- Keep `work/clearance/site`, `work/rc3/addon`, `work/rc2_full/broker` and `outputs/rc2_full/valkey_inventory.json` in place alongside the two application copies.
- Read `backups/local-archive/RESTORE.txt` before restoring files. Use `move-list.json` for moved paths and `inventory.json` for individual entries. Keep archives and private photos out of Git. The pre-cleanup CPU log is `backups/local-archive/work/phase22a.log`.
- **Next task** is to prepare the queue and Bulk fixes for the desktop in a separate staging copy. Preserve its launcher, broker paths and manifest. Verify cancellation during upload and processing, transient queue recovery and prevention of duplicate publication before switching builds.

## Phase 2.2 | Desktop queue recovery and Bulk cancellation

Source checkout only, on `v13.3-local-enhance`. The running desktop has not been updated. The single desktop worker reserves one job ID atomically in its private Valkey broker and retries failed record reads. It skips already finished jobs after a missed acknowledgement. This protects against transient connection failures while the broker retains its data. It does not provide recovery after loss of the ephemeral broker.

Bulk Cancel stops further submissions and sends one cancellation request for the active job even when the ID arrives after the click. The batch waits for confirmation or terminal status before allowing restart. A cancelled item is available for retry. Late output publication is checked separately by the API tests.

All 20 CPU tests passed with the saved archive and installed adapter checks. Zero CUDA initialization calls. The saved Enhance replay matched the pinned CPU digest. The difference from the archived GPU export remained 25 pixels. Generation was simulated. DeLight stays at 75% for Enhance and 50% for Uniform Swap and Bulk. Private review remains off. No deployment.

The Phase 2.1 and 2.2 code and regression suite are at `56bf600b1a8b3a7bc38ef6ab36af5f8d199ace14`. The following documentation commit removes 137 tracked historical Markdown reports. The first 22 are in `backups/phase22-test-reports/`. The other 115 and 11 ignored outputs are in `backups/phase22-markdown-audit/` with `inventory.json`. These backups are local only. Restore the relevant reports from the backups or the code commit before rebuilding historical evidence bundles that collect Markdown by wildcard.

## Phase 2.1 | Desktop CPU regression baseline

The permanent suite is in `work/source-push/tests/desktop_cpu/`. Run it from the source checkout using the instructions in `tests/desktop_cpu/README.md`. The suite runs in a temporary workspace with a separate Valkey process. It uses simulated generation and controlled model inputs. No GPU requests, runtime edits or deployment were made. Private review remained off. Single Enhance stays at 75% DeLight and Uniform Swap and Bulk stay at 50%.

The full run with the local adapter files and saved portrait archive passed 18 of 20 checks. The synthetic run passed 16, skipped the two optional checks and reproduced the same two failures. Both runs recorded zero CUDA initialization calls. CPU replay matched its pinned pixel digest. Compared with the archived GPU-matte export, 25 pixels differed by at most one color level per channel. Reference forwarding, adapter hashes, background and framing checks, owner-only access, ZIP export and backend cancellation passed. This run did not re-evaluate generated uniform fit or facial realism.

**Original Phase 2.2 plan (completed above).** Fix the two failures before further image changes. The Bulk browser handler stopped polling without sending a cancellation request. A Valkey record-read timeout after dequeue left a queued job with zero queue entries. A timeout before dequeue recovered. Test cancellation during upload and processing, durable job recovery and exactly-once publication. Keep both failing assertions enabled and rerun all 20 checks.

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

1. Check `http://127.0.0.1:8715/health` and `http://127.0.0.1:8715/api/health` first. Leave a healthy server running. If the app is stopped and a local start is intended, restore the launcher to its original location before running it. It resolves `work/local50` relative to the script directory, so running it inside the archive will fail. Run these commands from the session workspace root.

   ```powershell
   $launcher = '.\outputs\local-test\Start-Studio.ps1'
   if (-not (Test-Path -LiteralPath $launcher)) {
       New-Item -ItemType Directory -Path '.\outputs\local-test' -Force | Out-Null
       Copy-Item -LiteralPath '.\backups\local-archive\outputs\local-test\Start-Studio.ps1' -Destination $launcher
   }
   & $launcher
   ```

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
