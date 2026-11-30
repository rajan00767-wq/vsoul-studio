# V13.3.34 Professional School Uniform Selection

## Historical failure attribution

| Stage | What the historical photographic evidence establishes |
|---|---|
| Raw Qwen generation | V13.3.17–18 unprotected raw imagery already changes facial proportions, complexion rendering and hair before postprocessing. A continuous generated collar can coexist with identity degradation. |
| Human parsing and accessory ownership | V13.3.13 cached-generation controls changed ownership without changing the raw pixels. Garment texture could be admitted into a protected accessory layer. Missed tail segments and false accessories were measured. V13.3.19's dual-parser agreement still omitted some original garment and overlapped 40 reviewed braid-tie pixels on one case. |
| Face restoration | Hard token protection preserved more source appearance but produced stepped boundaries in raw decodes. The V13.3.18 native restoration reused the literal D decode and introduced a doubled hair contour. A face interior can match while the photographic head boundary worsens. |
| Neck compositing and garment blending | V13.3.14–16 independently found a backdrop gap at deeper collar openings, row-clipped usable target neck skin, a V-shaped neck seam and outer hair fringe. V13.3.15 also found double blending when already flattened subject RGB was used with partial alpha. Fixing coverage alone did not certify anatomy. |
| Preprocessing and postprocessing | V13.3.17 attribution controlled the source, garment and conditioning pixels across its protection arms. That comparison does not establish preprocessing as the cause of those specific face differences. Geometry registration, edge eligibility and flattened output alpha were demonstrated risks in later stages. Closing them cannot recover facial geometry already altered in a raw decode. |

The historical comparison shows the original, unprotected raw Qwen, protected raw Qwen, and the rejected pixel-space preview. These are archived photographs. No historical inference or legacy parser was restored for this batch.

## Controlled comparison setup

The boy, 18650 braids and 85338 FASHN failure cases use the same authorized sources and the same checked school-uniform reference in both engines. The intake verifies the original byte hashes, FASHN raw hashes and seed-42, 30-step generation claims. The common school profile specifies the exact reference badge and no tie. It uses an explicit approved variant. No student category is inferred from facial appearance. No different gender-specific variant was evaluated.

Qwen uses an admitted two-image edit with the student as Picture 1 and the garment as Picture 2. The verified four-step Lightning adapter uses seed 42, true CFG 1.0 and the existing quantized GGUF stream. Long-edge working size is 512 pixels for the portrait and 384 pixels for the reference before built-in conditioning. FASHN used maskless flat-lay tops, 30 steps and guidance 1.5. Raw resolution varies by engine and source aspect ratio. The comparison does not normalize away raw garment defects or apply background removal or school ID cropping. No pose, gaze or sunlight edit was included.

## Raw photographic decisions

- **Short-haired boy.** Both outputs are recognizable and remove the original denim shirt. FASHN has a more irregular inner placket and more plaid disturbance at the shoulder. Qwen gives a neater pointed collar, straighter visible button line and more regular checks. The source smile and hair silhouette remain recognizable, with smoother rendering of skin and hair detail. The framing does not show enough of the chest for a badge comparison. Both remain review candidates.
- **18650.png.** FASHN retains the braids and earrings but removes both yellow braid ties and distorts plaid near the braid boundaries. Qwen retains both yellow ties, the necklace and earrings. Its navy collar, center line and checked pattern are closer to the requested fit, although the badge lettering is visibly different and the source skin texture is smoother. Review required for badge and photographic fidelity.
- **85338.png.** FASHN destroys the face and garment geometry. Direct Qwen retains a recognizable face, the hair silhouette and source background, with a cleaner collar and front. The output retains some scan texture and tonal unevenness. This case was excluded from Phase 1 by the reviewed source gate. It demonstrates an engine difference on this source and cannot establish an eligible-source acceptance rate.

| Case | FASHN SFace diagnostic | Qwen SFace diagnostic | FASHN try-on | Qwen denoise | Qwen complete diagnostic | Qwen peak device memory |
|---|---:|---:|---:|---:|---:|---:|
| Boy | 0.969477 | 0.965108 | 65.01 s | 97.35 s | 310.35 s | 5,950 MiB |
| 18650 | 0.919207 | 0.915244 | 65.48 s | 108.44 s | 318.13 s | 5,896 MiB |
| 85338 | Unavailable | 0.984107 | 63.88 s | 107.45 s | 302.57 s | 5,896 MiB |

The Qwen complete diagnostic includes admission and cold loading. FASHN try-on excludes matte, export and loading. Neither column supports a claim of sub-minute production delivery. The Phase 1 comparison and separate shoulder and neck audit are the release decision records.

## Standardized reference feasibility

The approved flat-lay already shows a front-facing, pressed checked top, navy collar, straight placket and badge. The prepared preview translates it one pixel right and 22 pixels up on the original 800 × 1024 canvas. A pixel check verified that all 462,358 darker garment-region samples remained identical after translation. The preparation balances empty margins without altering the design. It offers no new garment-geometry hypothesis, so no fresh FASHN reference run was justified. The prepared preview is evidence only.

## Commercial and operational scope

The upstream 2511 and FASHN v1.5 main releases declare Apache-2.0. The comparison uses the previously verified local 2511 encoder, processor, tokenizer, VAE, GGUF conversion and Lightning artifact. The standalone Qwen2.5-VL-3B license is distinct; that model remains disabled. The current artifact registry and offline host still govern the complete assembly. These component findings do not grant production approval. [Qwen 2511 publisher](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) [FASHN v1.5 publisher](https://huggingface.co/fashn-ai/fashn-vton-1.5) [Standalone VL-3B license](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE)
