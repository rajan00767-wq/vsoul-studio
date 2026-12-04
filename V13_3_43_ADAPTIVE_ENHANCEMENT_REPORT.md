# V13.3.43 Adaptive Enhancement Report

**Status: completed (isolated CPU validation; production defaults unchanged).**

- **Model**: `DPRNet_512.tflite` (SHA-256 `29af2c780093bc12aea9b43005c2780abc14dee6dfdb4e3ebd73479dffa459fd`, BSD-2-Clause) on `ai-edge-litert==2.4.1` XNNPACK CPU delegate, single resident interpreter.
- **Facial-region adaptive routing** (central facial ROI, not whole-image luminance):
  - `face_luma_median >= 135`: `skip` (6/9 cohort images skipped).
  - `95 <= face_luma_median < 135`: `conservative` (`gain=1.0`, `local_strength=0.25`, `Lab chroma_blend=0.15`, optional `luma_sharpen amount=0.25, sigma=1.0`).
  - `face_luma_median < 95`: `moderate` (`gain=1.0`, `local_strength=0.50`, `Lab chroma_blend=0.15`).
- **Second-case uniform comparison (`9.jpeg`)**: Completed using cached `white_master.png` and `alpha.png` (`9_uniform_unchanged.png`, `9_uniform_raw025.png`, `9_uniform_prot025.png`, `9_uniform_sharp025.png`).
- **Underexposed portrait (`68226.png`)**: Moderate protected enhancement (`ls=0.50`, `Lab chroma_blend=0.15`) evaluated in `68226_uniform_mod050_prot.png`.
