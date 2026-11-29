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
