# V13.3.41 independent photographic enhancement

## Scope and controls

The operator explicitly authorized the exact V13.3.37 registered originals `68226.png` and `9.jpeg` for controlled reuse. Both original SHA-256 values matched the registered intake. These portraits contribute zero fresh independent validation cases.

The isolated runner used the admitted Qwen Image Edit 2511 GGUF, four-step Lightning adapter, seed 42, true CFG 1.0 and a 512-pixel portrait long edge. Each claim records one source image and the exact enhancement-only instruction. The V13.3.37 garment-only controls use the same generation settings with the approved badge-free 384-pixel reference and neck accessory REMOVE policy. The archived raw and finished controls were copied into the evidence without re-running them.

The CPU control used the existing bounded adaptive OpenCV implementation on the resize-matched source. The comparison includes the unaltered original, a resize-only control, the deterministic result, the fresh Qwen enhancement and the archived uniform output. Cheek luma and aligned local edge energy are diagnostic and can reflect noise, contrast or reconstructed detail. SFace is diagnostic. No automated identity acceptance threshold was applied.

## 68226.png

Qwen lifted the cheek luma median from 64.5 to 122 on the resize-matched comparison. The result looks brighter but redraws the glasses rims, sharpens and changes local facial contours, lightens the background and changes the original shirt collar and fabric appearance. Recognition and frontal appearance are broadly retained. The visual changes exceed lighting and clarity correction. **Rejected for a second pass.**

The deterministic control reached a cheek luma median of 75 with a smaller lift and retained the original features and clothing. SFace versus the original was 0.979467 for the resize control, 0.977988 for deterministic, 0.939841 for enhancement-only and 0.961052 for archived uniform-only. Enhancement took 74.43 s denoising and 237.89 s measured total, with 5,790.10 MiB sampled device peak.

## 9.jpeg

Qwen lifted the cheek luma median from 168 to 184. It replaced the original slightly tongue-forward expression with closed lips, rebuilt the moustache and mouth shape, smoothed skin texture, altered the hair sweep and shirt folds, and flattened the backdrop. The deterministic result retained the expression and styling with a cheek luma median of 168 and little visible change. **Rejected for a second pass.**

SFace versus the original was 0.988682 for the resize control, 0.988591 for deterministic, 0.820694 for enhancement-only and 0.970271 for archived uniform-only. Enhancement took 66.81 s denoising and 226.81 s measured total, with 5,784.10 MiB sampled device peak.

## Local runtime and offline verification

| Source | Component load total | Encode | Denoise | Decode | Measured total | Torch allocated / reserved peak | Sampled device peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| `68226.png` | 37.78 s | 21.86 s | 74.43 s | 8.77 s | 237.89 s | 5,401.26 / 5,440.00 MiB | 5,790.10 MiB |
| `9.jpeg` | 35.35 s | 21.47 s | 66.81 s | 6.19 s | 226.81 s | 5,390.58 / 5,434.00 MiB | 5,784.10 MiB |

Component loading sums encoder, transformer, VAE and adapter loading. Measured totals are from the existing runner and include its admission and smoke overhead. Per-stage values and exact diagnostic scores are in `comparison_metrics.json`. Two isolated processes reached inference, both with matching WFP event 5157 and Winsock 10013 evidence. Cleanup removed the version-scoped rule and restored the saved original No Auditing state. The selected regression suite passed 62 tests with one pytest plugin deprecation warning.
