# V13.3.42 Dedicated Photographic Enhancement

**Status: waiting for operator approval of the isolated DPRNet-512 CPU feasibility test.** This package contains the admission record, hashed model artifacts and prior controls. No dedicated-model photographs, scores, inference measurements or stage selection are available yet. The existing application environment and production defaults were left unchanged. Qwen remains the uniform replacement control.

## Cached photographic controls

The brief authorizes controlled reuse of the exact original `68226.png` and `9.jpeg`. Both match the registered V13.3.37 and V13.3.41 hashes. `11.jpeg` appears in the V13.3.37 intake, which records its prior use for school ID batch evaluation. No scope covering this dedicated experiment was found. Omit it from the initial run. The two reused cases contribute zero independent validation cases.

The archive includes exact sources, V13.3.41 conservative OpenCV outputs, archived Qwen uniform outputs, review previews, aligned facial close-ups and diagnostic measurements. The contact sheets also show the rejected V13.3.41 Qwen-enhancement controls. These are historical artifacts.

| Source | Resize-only cheek median | OpenCV cheek median | OpenCV SFace vs. source | Archived uniform SFace vs. source |
|---|---:|---:|---:|---:|
| `68226.png` | 64.5 | 75 | 0.977988 | 0.961052 |
| `9.jpeg` | 168 | 168 | 0.988591 | 0.970271 |

## Test after approval

1. Run DPRNet-512 in an isolated Windows CPU environment after pinning and verifying the local runtime. Process the exact originals and archived raw uniform photographs. Use one resident interpreter across the inputs and record cold load, warm median and maximum, process peak working set, and the cost of RGB processing and background compositing. Record input and model tensor sizes and confirm the runtime device. Production time remains unmeasured.
2. Compare unchanged images, the existing OpenCV control and DPRNet at `gain=1.0` and `local_strength=0.25, 0.5, 1.0`. Report the lowest strength that yields a visible improvement without quality regressions. Measure clipped highlights and shadows, noise, relative color shifts and aligned local texture. Visually assess expression, facial geometry, skin tone, hair, facial hair, glasses, accessories and garment color. Record SFace as a diagnostic against each unchanged input and the original where relevant. Require visual review.
3. Evaluate Route A first on cached uniform output using the existing registered alpha. Apply RGB corrections in the supported foreground interior with a transition back to unchanged pixels at partially transparent boundaries. Verify alpha bytes remain unchanged and compare white, blue and custom backgrounds for color spill and retention of fine hair and accessory edges. Use the existing BiRefNet HR matte and framing.
4. Consider Route B only if the original-image enhancement is visually acceptable and there is a specific improvement worth testing for survival through uniform generation. A later Route B trial requires explicit approval for up to two fresh uniform generations. Routine processing would apply at most one enhancement stage.

The engineering target is less than one second of warm enhancement overhead on suitable production hardware. The production targets remain under 60 seconds per photograph and 3,000 photographs within four hours at 750 per hour aggregate. Establish these on the production server.

## Regression and disposition

The selected regression suite passed 62 tests with one pytest plugin deprecation warning. Neither supplied checkpoint was loaded. No model dependencies were installed and no fresh Qwen generations ran. The next decision is approval of the isolated, cached-photo DPRNet-512 trial described above.
