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
