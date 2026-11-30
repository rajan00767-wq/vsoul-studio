# AI handover

## V13.3.14 training-free stabilization

Baseline branch began at 7c32aa9. The programmatic UniformSwapConfig switch is v13_3_14_ownership=True. It also accepts the boolean true in trusted job metadata. The switch defaults to false. The public UI sends the existing production settings and has no control for this experimental path. The source labels are forwarded only for the enabled compositor. Existing SAM, identity, matte, Qwen, validation and recovery responsibilities remain in place.

The change adds a supported registered neck underlay, a coverage-safe source garment transfer, an explicit unresolved-cloth review reason, and Porter-Duff union accounting on the opt-in path. Roll back by omitting the switch or setting it to false. The exact archived replay from the default path remains unchanged. No performance changes were merged.

Replay command from the repository root. Use a saved authorized non-frozen job and a spare GPU. Paths below are workspace-local:

    $env:PYTHONPATH='.'
    .venv/Scripts/python.exe scripts/replay_v13_3_14_ownership.py --saved outputs/debug_phases --job qwen_uniform_65f1b367 --output outputs/production_acceptance/v13_3_14_replay/supported

The replay reuses the existing generated candidate and runs local source/target parsing. It preserves paired RGB composites, JSON quality results, the experimental neck coverage, the transfer and uncertainty masks, and local runtime logs. These outputs contain private image data and stay out of Git. Report only aggregate counts and link to local artifacts. The criterion for promoting a change is a genuine improvement with passing existing quality safeguards on independent authorized cases, with no regression on frozen controls.

The saved replay clears the central gap but fails overall. Before rerunning anything, review the visible join, lateral holes, collar registration and source earring evidence. Thin tails, matching pattern generalization and negative safety remain open and must not be hid by aggregate results. Keep the custom-model work suspended. Release remains blocked pending independent evidence.

The pending UI cleanup and Redis reporting fix are separate existing changes. Do not include them in the V13.3.14 image-quality checkpoint.

## V13.3.15 foreground and neck replay

The programmatic switch is v13_3_15_foreground=True and defaults to false. Trusted metadata accepts only literal true. This experiment builds on the V13.3.14 ownership checks and leaves the separate V13.3.14 flag and its output available for a control. Roll back by disabling the new switch. No production defaults, protected cases or performance worktree files were changed.

Replay from a clean committed pipeline checkout using the existing authorized saved job:

    $env:PYTHONPATH='.'
    .venv/Scripts/python.exe scripts/replay_v13_3_15_foreground.py --saved outputs/debug_phases --job qwen_uniform_65f1b367 --output outputs/production_acceptance/v13_3_15/3ae415e
    .venv/Scripts/python.exe scripts/analyze_v13_3_15_foreground.py outputs/production_acceptance/v13_3_15/3ae415e

The replay rejects changes to HEAD or its tracked pipeline files while it runs. Keep the RGB and parsing artifacts in the local workspace. The garment remains face-registered and the current target neck is used only with semantic and matte support. Do not promote until the enlarged crops and independent authorized regressions pass with the existing quality gates.

## V13.3.16 source-first comparison

The independent v13_3_16_source_first switch defaults false and routes the result to review. The original production and V13.3.15 paths remain available. The deterministic comparison uses the registered archived target plate and segmentation cache, validates input hashes and saves all full-frame and enlarged outputs.

    $env:PYTHONPATH='.'
    .venv/Scripts/python.exe scripts/replay_v13_3_16_source_first.py outputs/production_acceptance/v13_3_15/3ae415e outputs/production_acceptance/v13_3_16/replay

The subsequent bounded generation script uses one previously authorized archived job with original prompt and references and hard latent restoration. Keep all photographs, diagnostic arrays and run logs local. Do not promote either experimental output based on the neck alpha count. Check the enlarged source comparison and retain the existing quality gates.

For the single source-latent generation and RGB comparison:

    .venv/Scripts/python.exe scripts/replay_v13_3_16_source_latent.py --saved outputs/debug_phases --job qwen_uniform_65f1b367 --output outputs/production_acceptance/v13_3_16/source_latent
    .venv/Scripts/python.exe scripts/compare_v13_3_16_source_latent.py outputs/production_acceptance/v13_3_16/bf40d8e outputs/production_acceptance/v13_3_16/source_latent

The first source-latent attempt was interrupted without a decoded candidate. Its log records one completed denoising step. The generation and comparison commands above are separate from the successful cached compositor replay.

## V13.3.17 generation-stage source protection

The semantic restoration path is available only through explicit experimental Qwen wrapper arguments and the archived runner. Defaults and quality gates are unchanged. The committed implementation is rooted in 0681bc0, adds exact-compatible source encoding reuse in 71d8de1, and adds synchronized five-block profiling and a native-fault/device-memory guard in 124b8ea. The old compositor trials and frozen fixtures remain available.

The hard B run initially crashed at the first transformer group without reaching restoration. A guarded retry decoded all four steps. It preserved far more face and hair appearance than archived A, but created a hard grid-shaped jaw and hair boundary. The weighted C run probes the boundary. The pilot mask audit at ec28a8f uses independent labels only for scoring. It flags missed garment ownership and incomplete genuine accessory coverage.

From the repository root, use an idle GPU and a new output directory:

    $env:PYTHONPATH='.'
    .venv/Scripts/python.exe scripts/replay_v13_3_17_generation.py outputs/production_acceptance/v13_3_17/new_B
    .venv/Scripts/python.exe scripts/replay_v13_3_17_generation.py outputs/production_acceptance/v13_3_17/new_C --weighted
    .venv/Scripts/python.exe scripts/summarize_v13_3_17_generation.py outputs/production_acceptance/v13_3_17

The runner watchdog is independent of the Qwen wrapper deadline. The profiler includes raw native decodes when available and keeps images and mask artifacts out of Git. Before another GPU experiment, review the B/C crops and launcher logs. Avoid further compositor reconstruction experiments without a new failure mechanism. Do not promote until the raw anatomy, garment replacement, and verified accessory outcomes are acceptable independently.

Weighted C completed in 406 seconds and preserved the visible face better than B by the recorded source-coordinate RGB measure, but its raw decode had a translucent V-shaped neck and collar artifact. Both decoded trials are rejected. The archived A raw shows why neither RGB error nor neck continuity alone is enough. The trial design is exhausted for this round. Any follow-up should first address transition ownership and the 16-pixel grid using independent garment and accessory references. Keep the opt-in path blocked from delivery.

## V13.3.18 conservative hybrid closeout

D uses the opt-in conservative mask in the existing experimental generator. The archived D decode was made at 08d0688. E uses the same raw decode and native head restoration, with measured evidence at d28fd29. No production behavior is enabled by either entry point. Keep D and E rejected. Removing fractional neck protection avoided C's translucent neck, but a hard jaw step remained. The single source matte layer did not reconcile both hair silhouettes. No further latent-mask variant was submitted.

From the repository root, replay into a fresh output directory:

    $env:PYTHONPATH='.'
    .venv/Scripts/python.exe -B scripts/run_v13_3_18_locked.py D outputs/production_acceptance/v13_3_18_new
    .venv/Scripts/python.exe -B scripts/run_v13_3_18_locked.py E outputs/production_acceptance/v13_3_18_new

The launcher uses the shared GPU lock in the read-only performance checkout. E runs existing parsers only and uses no diffusion. For future research, preserve the complete source silhouette and verify target neck and collar ownership in pixel space with independent annotations before another generation comparison.

## V13.3.19 pixel-space feasibility closeout

The standalone pixel garment replay uses the archived V13.3.18 D decode and source parser evidence with a hard source-coordinate write boundary. It preserves the protected head exactly but retains substantial old clothing around the broken collar. Its images are rejected diagnostic previews. No production setting enables the path. FLUX.1 Fill dev and IDM-VTON were screened out for the commercial local route. Keep the latent approaches closed and require a qualified mask-conditioned garment generator and independent collar references before another photographic benchmark.

## V13.3.20 FASHN and camera-facing pose

FASHN v1.5 was audited at upstream 7c0f10a. Run the isolated benchmark with scripts/benchmark_v13_3_20_fashn.py and the exact archived source and uniform paths documented in the runtime report. The masked alternative uses --masked. The research-only SegFormer parser remains a commercial blocker even in segmentation-free mode. Both raw decodes, the device samples, dependency inventory, pose metrics and enlarged crops are local artifacts.

The opt-in pose router skips acceptable measured head angles and uses OpenCV only for simple roll. Qwen pose-only correction requires a validated callback and source-identity check. Post-try-on framing requires complete pose, identity and quality evidence. Source pitch was about −7.13°. Direct FASHN retained it at −7.35° with ArcFace 0.9935 and no pasted neck. A complete pose-corrected FASHN comparison was not produced. No independent diffusion batch, production promotion or performance-branch merge followed.

## V13.3.21 commercial license gate

AGENTS.md persists the user's zero-cost commercial policy. MODEL_LICENSE_REGISTRY.md is the checkpoint-level review and records blocked components and remaining dependency and offline gates. The official FASHN parser, InsightFace weights and Qwen2.5-VL-3B are rejected for commercial use. No compatible cleared FASHN parser was identified and no F1/F2 generation occurred. The model-free pose evidence helper remains standalone. Keep FASHN Direct as archived comparison evidence and existing settings unchanged pending license remediation.
