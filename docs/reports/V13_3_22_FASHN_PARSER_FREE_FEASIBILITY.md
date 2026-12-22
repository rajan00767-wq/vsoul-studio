# V13.3.22 FASHN parser-free feasibility

The pinned FASHN VTON 1.5 implementation supports parser-free conditioning for `segmentation_free=True`, `garment_photo_type="flat-lay"` and `category="tops"`. The isolated build is derived from Git blobs at revision `7c0f10af3f91ad4048fe9729c470a13ef905d25a`. It preserves the upstream license and records the digest of each materialized file. [Pinned upstream source](https://github.com/fashn-AI/fashn-vton-1.5/tree/7c0f10af3f91ad4048fe9729c470a13ef905d25a)

| Stage | Pinned FASHN behavior on this configuration |
|---|---|
| Import and initialization | The pipeline and agnostic module import parser objects. The constructor initializes the parser after try-on and DWPose. No parser value enters the transform setup. |
| Person preprocessing and pose | The original RGB is resized before parsing and sent to DWPose as BGR. The drawn person pose is independent of semantic labels. |
| Garment preprocessing and pose | The flat-lay RGB is resized and independently paired with the existing dummy garment pose. |
| Masks | Both predictions and category-derived semantic label IDs are computed upstream. The person helper immediately returns its RGB copy and the garment helper skips its masking branch and returns the incoming RGB. |
| Model input | Resize/pad, nearest-exact pose mapping, normalization, replication, category ID 1 and inference dtype produce five conditioning tensors. The isolated fork retains this code. |
| Denoising and output | The sampler consumes the five tensors and sampler parameters. The fork preserves the upstream Euler loop, CFG, clamp, PIL conversion and output unpadding. |

The builder removes both parser import routes, parser initialization, semantic preprocessing and its package requirement. It also removes the remote checkpoint fallback and retains local safetensors loading. The fork rejects masked, on-model, and non-top requests before pose or sampling work.

The CPU test captures both calls immediately before the sampler, compares all five tensors and sampler parameters, and checks the unpadded output dimensions. Reference preprocessing executes the pinned disabled-masking function bodies with sentinels that raise on access. A shared fixture supplies source pose points and the sampler captures inputs without denoising. The test covers FP32 and BF16 and checks that absent weights fail locally. A Python import blocker and open audit hook guard against restricted parser access. These results establish exact conditioning equality for the tested inputs and the unchanged transform path. Archived F0 lacks intermediate conditioning tensors. No new photographic output or GPU parity was measured.

Materialize a new destination from the repo root with the existing VSoul interpreter:

```powershell
.venv/Scripts/python.exe scripts/build_v13_3_22_fashn_parser_free.py outputs/production_acceptance/v13_3_20_lab/upstream outputs/production_acceptance/v13_3_22/fresh_fork
```
