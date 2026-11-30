# V13.3.26 targeted quality stabilization

The V13.3.25 checkpoint was pinned as v13.3.26-pre-stabilization before edits. V13.3.26 replayed all four raw files and registered 16-bit mattes. The replay checked all V13.3.25 image hashes and the V13.3.24 baseline lock. It used no GPU, FASHN rerun, BiRefNet rerun or pose correction. FastAPI and production defaults retain their existing contracts.

## Framing and background replay

The planner fits the face-connected head envelope and enforces centering, crown margin and upper-chest coverage. Solid headroom is bounded and requires a clear top edge. Estimated original face resolution is checked before resizing. The matte describes opacity, so lower ribbon portions away from the head envelope remain unverified. Passport candidates are 413 × 531 at 300 DPI. Camera-facing and passport authority acceptance remain review-required.

| Case | Replay observation | Disposition |
|---|---|---|
| Short-haired boy | Crop top moves from 9 to −6 px, adding six white rows and giving the crown more room. Upper chest remains visible. | Accepted for development delivery review. |
| White ribbon | Right edge moves from 443 to 489 px and bottom from 456 to 487 px. More upper ribbon and hair are visible. The lower tail remains unverified and the generated collar is uneven. | Reject automatic delivery. Keep the wider comparison candidate. |
| Blue bows and braid ties | Crop includes the observed generated head envelope. Navy fabric shapes, altered ties and surviving shoulder checks remain visible in the raw. | Reject. |
| Pink bow | The prior crop starts at row 31, cutting into an envelope beginning at row 11. A new native review crop begins at row 1 and includes the bow. Effective original face height is 66.7 px. | Reject passport export for insufficient source resolution. |

The cached compositor accepts white, blue, green, grey, any six-digit HEX color and straight-alpha RGBA PNG. It normalizes uint16 alpha by 65,535 and validates the requested RGB on clear-background pixels or the resulting RGBA alpha against the matte. All 24 replay combinations passed. White masters differ from the prior unquantized matte result by at most one 8-bit code value per channel. Saturated blue and green on the white-ribbon case expose some retained source shade at fine hair and ribbon edges. The cached RGB already contains mixed edge colors. This round applied no RGB unmixing, erosion or overlay.

## Blue-bow failure

The control uses the pinned fork's actual resize and padding code. The 1106 × 1422 portrait pre-resizes to 672 × 864 and fits to 576 × 740 with 62 px of padding at both ends. The 800 × 1024 flat-lay pre-resizes to 675 × 864 and fits to 576 × 737 with 63 and 64 px of vertical padding. Unpadding returns every resized pixel in both controls. The outer shoulders and bows survive the geometric preprocessing. The garment conditioning includes the entire flat-lay, including the sleeves.

DWPose takes the pre-resized person and provides pose geometry. Flat-lay conditioning uses the existing dummy garment pose. Cached observations found one person and 68 supported facial landmarks for the blue-bow case. Neither stream supplies accessory or garment ownership. The full original RGB supplies both the bows and competing source shoulder checks, with no explicit preserve-accessory or remove-shoulder constraint. The failures first appear in the raw generated output, before BiRefNet. This rules out geometric clipping and matte introduction. The evidence cannot uniquely identify the learned denoising behavior responsible. The supported maskless flat-lay tops configuration and 30 steps were preserved.

## Qwen and delivery cost

The tokenizer discrepancy came from comparing a materialized LFS artifact to its Git pointer ID. The processor tokenizer matches the publisher LFS SHA-256. Vocabulary IDs and all four pose and special-token probes matched. The actual loader uses the repo's 64-channel config, which matches the pinned publisher semantically and the existing GGUF's 64 × 3072 image input projection. The incompatible 128-channel cache file is outside that loader path. Qwen remains held pending admission of the isolated pose runtime and a qualified correction input. A/B/C/D routing is preserved. Real-photo yaw, pitch and gaze remain unqualified. [Pinned publisher snapshot](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

Cached replay took 0.21–0.38 s per case for six backgrounds plus framing and PNG writes. It used no GPU. The previous measured inference range was 62.76–66.85 s per case and the highest sampled memory was 6,681.76 MiB. Those historical figures were not remeasured. Sixteen focused regression tests passed.

## Changed files

- scripts/v13_3_26_delivery.py implements framing, compositing and validation.
- scripts/replay_v13_3_26_delivery.py runs hash-checked replay and single-background export.
- tests/test_v13_3_26_delivery.py covers framing, source detail, opacity and protected files.
- MODEL_LICENSE_REGISTRY.md records the Qwen provenance resolutions.
