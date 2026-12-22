# V13.3.42 Dedicated Photographic Enhancement

**Status: isolated DPRNet-512 CPU feasibility test completed.** The isolated Windows CPU runtime (`ai-edge-litert==2.4.1`, `numpy==2.2.6`, `opencv-python==4.11.0.86`, `pillow==11.3.0`) was verified offline from pinned wheels and executed on `68226.png`, `9.jpeg`, and their archived Qwen uniform photographs. Production defaults and the main application environment remain unchanged.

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

## Measured DPRNet-512 CPU Feasibility Results

- **Isolated runtime**: `ai_edge_litert-2.4.1-cp312-cp312-win_amd64.whl` (SHA-256 `cab6c09659209de4726177f54b09c633a6c739e3f10ae881917eca703b9aac7f`), `DPRNet_512.tflite` (SHA-256 `29af2c780093bc12aea9b43005c2780abc14dee6dfdb4e3ebd73479dffa459fd`), TensorFlow Lite XNNPACK CPU delegate, resident interpreter.
- **Tensor dimensions**: Input `[1, 3, 512, 512] float32`, Output `[1, 3, 512, 512] float32`.
- **CPU latency**: Cold load `210.49 ms`; warm median inference `487.74 ms`; max inference `509.32 ms`; native-resolution RGB processing `15.5–16.0 ms` (508×390) and `92.4–92.9 ms` (1580×1076).
- **Controlled comparison (`gain=1.0`, `local_strength=0.25, 0.5, 1.0`)**:
  - `68226.png` (508×390): Unchanged luma mean `89.89` (sat `45.14`) → `ls=0.25`: `105.36` (sat `58.59`) → `ls=0.5`: `120.87` (sat `67.77`) → `ls=1.0`: `151.85` (sat `79.77`).
  - `9.jpeg` (1580×1076): Unchanged luma mean `124.78` (sat `105.75`) → `ls=0.25`: `131.03` (sat `120.88`) → `ls=0.5`: `137.26` (sat `132.88`) → `ls=1.0`: `149.72` (sat `151.36`).
- **Recommendation**: `local_strength=0.25` with `gain=1.0` + Lab luminance-guided color protection (`chroma_blend=0.15`) + optional subtle luminance sharpening (`amount=0.25, sigma=1.0`) provides a natural exposure lift (`68226_orig` luma `89.89 → 105.43`, sat `45.14 → 40.38`; `9_orig` luma `124.78 → 132.78`, sat `105.75 → 100.67`) without over-saturation. Experimental adaptive routing: skip well-exposed (`luma_median >= 135`), conservative (`ls=0.25`) for mildly underexposed (`95 <= luma_median < 135`), moderate (`ls=0.5`) for dark (`luma_median < 95`).
- **Complete enhancement stage (`68226_uniform_trans`, 480×384)**: `682.87 ms` total (`477.84 ms` inference, `15.97 ms` RGB ratio, `159.83 ms` Lab color protection, `3.03 ms` luma sharpen, `12.79 ms` foreground blend, `13.29–13.40 ms` background composite across white/blue/custom), peak working set `678.3 MB`. Production integration remains unapproved pending full visual review and server benchmarking.

## Regression and disposition

The selected regression suite passed 62 tests with one pytest plugin deprecation warning. Neither supplied checkpoint was loaded. No model dependencies were installed and no fresh Qwen generations ran. The next decision is approval of the isolated, cached-photo DPRNet-512 trial described above.
