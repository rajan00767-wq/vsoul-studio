# Natural facial detail and school-ID framing

## Facial-detail attribution

The exact stage that produces the visible smoothing in the historical Mandarin portrait is **unresolved**. The available uploaded 19590 copies share SHA-256 `c0fed1de6547fed6a22ea44a1b9f5cd048b215fda126d7abefa22e85510418c0`. The 390×508 upload has low source detail and visible image noise. The 432×576 file named `halo_diag_19590_qwen_raw.png` already has a normalized selected-blue background. The exact source-conditioning PNGs and untouched VAE RGB for that historical generation were unavailable.

The evidence pack reconstructs the documented 432×576 diffusion input and 192×256 encoder file using the runner's Lanczos resize path. They are labeled reconstructions. In the eye-registered display, cheek luminance high-pass RMS was 2.697 on the upload, 2.500 on the reconstructed diffusion canvas, 1.105 on the reconstructed encoder input, 1.023 on the archived normalized candidate, and 1.120 on the delivered replay. These values describe local contrast, including noise, interpolation and structure. They are neither identity measurements nor estimates of natural pores. The reconstruction proves that the encoder input resize can attenuate source detail. It does not isolate the separate Qwen-generation and VAE contributions. The previous same-size alpha replay changed the central facial core by at most one RGB level per channel.

The Uniform Swap runner consumes the existing Mandarin edit prompt and prepends the selected flat-backdrop instruction. This caller supplies no negative prompt and no generic portrait fallback. The existing Mandarin instruction already limits the edit to clothing, forbids beauty treatment and face regeneration, and protects facial features, expression, complexion, natural skin texture, bindi, earrings, hairline, and braids. The wording and model/generation settings were preserved. No sharpening, grain, reconstruction, or original-RGB face overlay was applied. The 0.830 SFace cosine is the earlier biometric diagnostic and does not quantify perceived facial resemblance.

An authorized future run can compare the decoded pixels with the saved RGB source, image inputs passed to diffusion, actual resized image files passed to the isolated encoder, exact prompt text, untouched VAE RGB, normalized candidate and delivery. The encoder's own processor may make additional tensor-level transformations. Encoder fallback retries are disabled for the shared school-uniform run.

## Deterministic school-ID framing

The planner locates the face and the crown of its connected matte component, centers horizontally on the eyes where source bounds allow, and fits the upper chest with the requested aspect ratio before the frozen alpha-aware export. It can add a small top margin above a verified intact crown. It requests review when the crown touches the source boundary or when face and crop geometry cannot support the requested framing. The 19590 Mandarin cache has its crown at row 0. It cannot be accepted as a complete-crown school-ID photograph, and no blank margin was added to that cache. Experimental generative reconstruction stayed off.

| Cached foreground | Headroom | Eyes from top | Chest below face |
| --- | ---: | ---: | ---: |
| 10 | 5.93% | 39.7% | 27.2% |
| 11 | 5.98% | 43.0% | 23.5% |
| 12 | 5.92% | 37.4% | 32.2% |
| 14 | 5.92% | 38.2% | 24.0% |
| 68226 | 5.91% | 37.1% | 34.6% |
| 75260 | 5.91% | 39.0% | 31.0% |
| 78990 | 5.92% | 38.8% | 34.3% |
| 8 | 5.91% | 40.5% | 28.2% |
| 9 | 5.92% | 41.0% | 24.7% |

All nine exported 600×800 PNGs with 299.9994 DPI metadata, complete visible crowns, and centered eyes horizontally at 49.64–50.28%. Source framing limits eye-height uniformity. The visual comparison includes cached texture, lighting and matte defects already present in the underlying portraits. These are geometric validation examples, with photographic review still required. The reviewed crop preserves source shoulder proportions. All nine also exported successfully at 413×531 and the same DPI, with headroom in the same range.

## Commercial admission and browser evidence

- The prior working checkout's SCHP availability function returned false. The integrated path now explicitly supplies `use_schp=False` and uses the declared local, hash- and notice-checked BiRefNet HR package. The guided matte, frozen halo thresholds and compositing math are unchanged. The previous generic loader's alternate Hub checkpoints and network fallback are outside the shared path.
- A real CPU matte run on the archived normalized input exercised the actual admitted package. It completed with zero SCHP availability/fusion calls and zero attempts to open restricted weight files or make network connections under the audit hook. This is evidence for that path, with legacy routes outside the exercised scope.
- Missing face-model files, multiple detected faces, a crop with too little garment below the face, and a face detected in the extracted crop fail closed. The runner rejects a failed extraction before Qwen. A close crop of the uploaded 19590 portrait produced the expected insufficient-garment rejection with the actual YuNet detector. A face detector can miss faces, so a zero-detection classification alone provides no guarantee for arbitrary uploads.
- The exact local Qwen runtime review records `held`. The worker now checks that release decision before opening Qwen for Uniform Swap. Microsoft Edge submitted one real `POST /api/uniform` request and received HTTP 200 queue admission. Redis database 15 recorded the actual worker result as `failed` with `COMMERCIAL_RELEASE_BLOCKED`. The corresponding browser poll displayed that result. The held release and unavailable historical decode prevented production photographic acceptance. Actual Qwen diffusion invocations in this task were **zero**.

## Regression triage

The prior 134 IDs were reviewed by relevance to the current browser/worker flow. The per-ID file identifies 25 active acceptance priorities, 99 obsolete expectations or distinct legacy contracts, 9 restricted or retired model paths to trace, and 1 fixture/suite interaction. These are triage groups and do not claim that an older test harness proves a current route defect. The isolated FASHN exact-conditioning test passed on both trees with the same fixture, which the baseline copy had initially skipped.

Active findings and priorities:

1. **Photographic QA and approved delivery**. The cached portrait is smooth and crown-clipped. Geometry changes were validated on nine cached portraits. Browser/Redis admission stopped the held runtime, so there is no new photographic qualification, manual approval, or approved-only delivery evidence for a generated Qwen portrait.
2. **Identity rejection and uniform fidelity**. Identity thresholds and the Mandarin prompt are preserved. Recorded source/conditioning artifacts will let QA distinguish generation drift from preprocessing. An actual mismatched-face rejection, acceptable collar/fabric result and reference-conditioned fidelity on a newly generated portrait remain unverified.
3. **Accessories and job isolation**. Remain behavioral acceptance requirements even where old tests assert retired prompts or overlay mechanisms. One Redis job and unique diagnostic naming were checked. Cross-job accessory isolation and new bindi/earring retention have yet to be exercised with generation.
4. **Framing and reference isolation**. The old export missed the 6% target and treated a clipped crown like a normal output. The new planner distinguishes those cases. The detected-face fallback in garment conditioning has been removed and is covered by a negative test.
5. **New failures during integration**. Two prior matte tests initially failed because their mocks intercepted the old broad loader. Both mocks now target the admitted loader, retain the original pixel assertions and also assert SCHP is off. No tests were deleted, skipped, or relaxed for this work.

The final full run completed with 773 passed, 134 failed, and 6 skipped, with exactly the previous 134 failing IDs. The focused run passed 46 tests.

The inspection images, browser and Redis records, trial framing PNGs, numerical results and per-ID triage CSV are in `outputs/production_acceptance/natural_face_school_id`. The production decision remains open.
