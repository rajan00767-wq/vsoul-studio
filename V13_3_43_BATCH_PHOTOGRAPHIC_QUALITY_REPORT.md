# V13.3.43 Batch Photographic Quality Report

- **Correct Qualified Cohort (9 V13.3.37 photographs)**: `78990.png`, `68226.png`, `75260.png`, `8.jpeg`, `9.jpeg`, `10.jpeg`, `11.jpeg`, `12.jpeg`, `14.jpeg` (excluded `7.jpeg`, `6.jpeg`, `13.jpeg`).
- **Inputs**: Cached Qwen uniform outputs (`white_master.png`) and registered BiRefNet mattes (`alpha.png`) from `v13_3_37/fresh_finishing/`, with per-image SHA-256 provenance recorded in `v13_3_43_final_metrics.json`.
- **Detail-Protected Enhancement**: Low-frequency Lab luminance gain (`sigma=5.0` Gaussian-smoothed ratio) + `Lab chroma_blend=0.15` + sharpening disabled on noisy portraits, preventing high-frequency facial noise and hair-contrast amplification.
- **Adaptive Routing**: 7/9 well-exposed uniform outputs (`face_luma_median >= 135`) were skipped; 2/9 underexposed outputs were enhanced.
- **Evidence**: 73 files (white/blue/custom comparisons, facial close-ups, provenance, metrics, and `sha256_manifest.json`) packaged in `V13_3_43_PHOTOGRAPHIC_EVIDENCE.zip`.
