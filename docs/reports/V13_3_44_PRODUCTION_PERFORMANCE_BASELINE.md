# VSoul Studio — Production Performance Baseline (V13.3.44)

- **Git checkpoint**: `5f065f9` (`v13.3-production-stabilization`)
- **Production targets**: `< 60 s` per uniform-swap photograph on the production GPU server; `3,000` photographs in 4 hours (`750/hr` aggregate, i.e., `<= 4.8 s` effective per-photo fleet cadence).

## Observed Local Baseline (Windows CPU / RTX 5050 Laptop)
- **DPRNet-512 (isolated LiteRT CPU, resident interpreter)**:
  - Cold model load: `210.5 ms`
  - Warm inference: `487.7 ms` median (`509.3 ms` max)
  - Complete enhancement + Lab protection + compositing stage: `616.6 ms` median (`687.9 ms` p95, `695.8 ms` max), peak working set `560.8–678.3 MB`.
- **Per-subprocess DPRNet overhead (current `enhance_foreground_dprnet_512`)**:
  - Spawning `.venv_litert_v13_3_42` per enhanced image adds process startup + cold load overhead; replacing this with a persistent resident LiteRT worker eliminates repeated `~210 ms` cold loads.

## Optimization Recommendations (Before Changing Inference Settings)
1. **Persistent resident DPRNet-512 worker**: Keep one resident LiteRT CPU interpreter alive across jobs instead of spawning a subprocess per enhanced image.
2. **Resident Qwen + BiRefNet models**: Keep Qwen Image Edit 2511 GGUF, text encoder, VAE, and BiRefNet HR resident in GPU VRAM across jobs (no per-job reload).
3. **Single-pass unified Qwen generation**: Keep `VSOUL_UNIFIED_BG_PROMPT_ENABLED=1` and `steps=4`, `true_cfg_scale=1.0`, avoiding automatic retries on minor warnings.
4. **Production GPU server benchmarking**: Measure cold init, prompt encoding, 4-step diffusion, VAE decode, BiRefNet, DPRNet, adaptive validation, and peak VRAM/RSS on the target production GPU server to size concurrency for `750/hr`.
