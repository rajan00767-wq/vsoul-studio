# V13.3.46 GPU Memory Report

- **Local RTX 5050 (8GB)**: Safe memory-aware offloading preserved; DPRNet-512 runs on CPU (`560.8–678.3 MB` system RSS, `0 MB` GPU VRAM).
- **Production GPU Server**: Configurable residency without unnecessary CPU offloading when sufficient VRAM is available.
