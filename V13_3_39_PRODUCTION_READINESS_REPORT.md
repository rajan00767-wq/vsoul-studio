# V13.3.39 Production Readiness

The bounded source-preparation trial completed two fresh Qwen generations on 68226.png and no others. The portrait output canvas remains 400 × 512 with a 512-pixel long edge; the reference, seed 42, four-step adapter, true CFG 1.0 and existing prompt match the historical control. The two fresh paths differ only by pre-resize exposure, with both using the same selected source crop.

Neither fresh raw establishes materially improved professional photographic quality. A crop can reallocate the input budget and increased the face footprint, but the generated comparison changes visible facial characteristics and has lower original-to-raw SFace diagnostics. The mild pre-exposure lift reaches C without correcting all underexposure. Keep the existing validated geometry and opt-in deterministic lift. The data do not establish technical necessity or commercial admission for a new enhancement model. Any future model proposal requires explicit checkpoint licensing and a matched-input identity, texture and memory benchmark before it can be considered.

| Arm | Local Qwen time | Peak sampled device memory |
|---|---:|---:|
| A historical control | 235.15 s | 5958.10 MiB |
| B crop only | 233.32 s | 5998.10 MiB |
| C crop with bounded exposure | 236.70 s | 5998.10 MiB |

Cached source preparation used about 0.20 seconds on 68226.png. The CPU-only admitted VAE codec measured a small detail reduction independent of diffusion on three tensor cases. BiRefNet loaded in 16.16 seconds and the two-arm matting and finishing worker took 22.28 seconds end to end, with 3208.60 MiB peak CUDA allocated and 4400.00 MiB reserved. Both new experimental crops passed geometry and kept accessories in visual review. No final was approved. The original nine review candidates and both prior 7.jpeg failures remain unchanged.

Matching Windows Filtering Platform deny events were verified for both generation workers, the CPU codec worker and the finishing worker. The delayed arm C collection completed without repeating generation. Audit policy was restored to No Auditing and the temporary outbound rule removed. All 60 selected Windows regressions passed. No changes were made to the frozen cases, production defaults or performance worktree. Production throughput and latency remain unmeasured.
