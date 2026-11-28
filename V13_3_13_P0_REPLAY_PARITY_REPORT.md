# V13.3.13 P0 replay parity

The isolated script reproduces the benchmark's current ownership equations
using each frozen mask. It evaluates the same Recovery baseline with
`mode="D"` and `recover_accessory=True`. It applies the same matte and
head/neck exclusions and the same dual-parser hair guard to accepted
accessory pixels. The candidate RGB, registered garment alpha, affine and
source edge-treated RGB are loaded from the frozen cache. Coverage is
enabled, background is (211, 211, 211) and the existing Porter-Duff
blends apply in garment, skin, then joint source order.

| Replay | Final RGB pixels differing from archived output |
|---|---:|
| P0 frozen S2 | 0 |
| P1 presence gated | 0 |
| P2 validated positives | 0 |

The P0 regression test also verifies exact effective garment, skin and
joint alpha equality against the archived S2 arrays. The fresh P0
photograph is therefore a valid direct control. Its effective configuration,
reference and input SHA-256, frozen affine and exact resulting array layers
are in the evidence package. No model, diffusion or registration was
rerun for this comparison. An existing face recognizer was used separately
for evaluation.
