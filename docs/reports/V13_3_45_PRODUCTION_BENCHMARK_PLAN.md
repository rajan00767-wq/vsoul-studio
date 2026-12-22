# V13.3.45 Production Benchmark Plan

- **Targets**: `< 60 s` per uniform-swap photograph on the production GPU server; `3,000` photographs in 4 hours (`750/hr` aggregate).
- **Plan**: Benchmark cold init, prompt encoding, 4-step diffusion, VAE decode, BiRefNet HR, resident DPRNet-512, adaptive validation, and peak VRAM/RSS on the target production GPU server before enabling production feature flags globally.
