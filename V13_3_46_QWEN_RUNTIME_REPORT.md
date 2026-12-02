# V13.3.46 Qwen Runtime Report

- **Baseline**: Frozen quality checkpoint `5f065f9`.
- **Residency**: `Qwen Image Edit 2511 GGUF` (`Q4_K_M`) + 4-step Lightning adapter + `BiRefNet HR` + persistent `DPRNet_512.tflite` LiteRT CPU worker.
- **Production benchmark script**: `scripts/benchmark_production_v13_3_46.py` (configurable `--api-url`, `--image`, `--runs`, `--out-json`).
