# V13.3.44 Final Integration Report

- **Model configuration**: Frozen (`Qwen Image Edit 2511 GGUF`, `512/384`, 4-step Lightning, seed `42`, true CFG `1.0`, badge-free uniform reference, neck accessory REMOVE, `DPRNet_512.tflite` conditional enhancement, BiRefNet HR, YuNet, DWPose, SFace, adaptive framing).
- **Canonical foreground & alpha**: Single-pass compositing from `transparent_master.png` (3/9) or SHA-256-verified raw Qwen RGB + dimension-matched `alpha.png` (6/9), with `0/9` `white_master.png` fallback.
- **Historical framing**: Restored exact `adaptive_replay_receipt.json` `crop_box` coordinates for all 9 qualified photographs, resampled to `384 × 480` at `240 DPI`.
- **Regression tests**: `tests/test_v13_3_38_finishing.py` + `tests/test_v13_3_44_compositing.py` — **11 passed in 1.12s** (logged in `V13_3_44_REGRESSION_RESULTS.txt`).
