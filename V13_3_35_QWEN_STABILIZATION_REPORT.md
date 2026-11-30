# V13.3.35 Qwen Direct School ID Stabilization

The experimental Phase 1 profile requires a badge-free uniform. The prompt removes badges, logos, emblems and lettering shown in either input and requires the surrounding cloth and plaid to continue through those areas. The approved tie choice stays independent. Badge inclusion remains configurable outside this profile. No logo reproduction, replacement lettering or badge placement was attempted.

This version uses the admitted Qwen direct route. FASHN remains available as the secondary engine. No hybrid refinement, new model, pose generation or restoration was used. Existing approval and production defaults are preserved.

The V13.3.34 outputs are historical references because they used a badge-preserving prompt. The matched resolution test first establishes a fresh 512/384 badge-free baseline and compares higher resolution against that same prompt. This prevents attribution of a prompt change to resolution.

The target of under 60 seconds end to end and 750 photographs per hour applies to the production GPU server. RTX 5050 results are development measurements. They do not establish whether the future production server meets either requirement.

| Fresh run | Cold loads (s) | Prompt encode (s) | Denoise (s) | Decode (s) | End-to-end (s) | Peak CUDA allocated / reserved (MiB) | Peak sampled device (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Boy A | 36.73 | 21.67 | 79.64 | 8.10 | 239.54 | 5560.01 / 5610.00 | 5960.10 |
| Boy B | 36.92 | 23.03 | 121.85 | 17.61 | 292.93 | 5774.40 / 5804.00 | 6154.10 |
| Braids A | 35.40 | 22.54 | 74.66 | 7.12 | 233.19 | 5530.42 / 5556.00 | 5906.10 |
| Earrings A | 37.72 | 28.68 | 80.95 | 7.36 | 258.69 | 5539.02 / 5580.00 | 5930.10 |

Cold loads sum the text encoder, transformer, VAE and adapter load timers. The isolated process includes runtime and offline startup, GPU smoke, component admission, staging and diagnostics. No resident production GPU timings were taken.

BiRefNet loaded in 19.89 seconds, produced the selected boy matte in 1.60 seconds and composited and exported three review previews in 0.24 seconds. The isolated finishing process took 27.56 seconds in total. CUDA allocated and reserved peaks were 3208.60 and 4400.00 MiB. Finishing did not call Qwen.

The 512/384 result is the experimental configuration to retain for broader review. Raw face smoothing and local warp were already present upstream of the matte. Raising the working resolution changed the vision and VAE inputs but did not resolve these defects. Four fresh generations covered three approved sources. The earrings result copied the reference crest and failed the badge-free requirement. Prompt compliance varied across the same 512/384 configuration and same reference. For a separate experiment, use an approved flat-lay of the actual badge-free uniform with the same fabric and tie configuration, and retain whole-image review for residual source or reference markings. This round used the existing reference unchanged. Keep flagged photographs in manual review. Measure throughput separately on the intended production hardware once quality is confirmed.


All four generation PIDs and the finishing PID have matching Windows Filtering Platform deny events and Winsock denial receipts. The temporary firewall rule was removed and the original Filtering Platform Connection audit state was independently verified as No Auditing.

The normal Windows regression run passed all 36 tests. A restricted-shell rerun of a smaller selection timed out inside the pre-existing live-only subprocess test. That test passed in the normal Windows run. Seven dedicated prompt and Phase 1 validation tests also passed in the restricted shell. The evidence includes both environments' completed logs.
