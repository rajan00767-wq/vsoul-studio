# V13.3.13 joint ownership follow-up

Configuration H retains frozen A and D and adds two explicit opt-in switches
to the existing experimental D compositor call. Three follow-up arms enable
transfer safeguards, accessory recovery, or both. The experiment uses the same
cached Qwen candidate, frozen semantics and registration in every arm.
The accepted annotations are read exclusively by the evaluation script.

A bounded four-neighbour graph compares paths to independently accepted
accessory seeds and surrounding confirmed garment. Paths pay for source Lab
edges, low-frequency appearance changes and local texture differences.
Consensus hair, the protected face and hard skin evidence block paths.
A hair-derived accessory transfer requires accessory support from the graph.
When graph evidence is inconclusive, an independently proposed legacy
accessory edge can retain pre-existing alpha while its ownership remains
uncertain. Firm garment needs local semantic agreement and structural
continuation or the existing repeated garment pattern check. The safeguard
blocks confirmed garment from both protected source alpha layers.

Recovery uses a positive accessory path to admit previously claimed pixels
and enclosed foreground where source evidence supports ribbon. Enclosure only
defines a search domain. Hair-like openings, skin-like enclosed pixels,
near-skin rejections, matte background and firm garment remain excluded.
Recovery can override weak skin rejection away from the confirmed neck.
No source mask is globally restored or eroded. The completed Porter-Duff
coverage correction is unchanged.

| Metric | Frozen A | Frozen D | Safeguards | Recovery | Combined |
|---|---:|---:|---:|---:|---:|
| Hair precision | 85.45% | 94.27% | 94.27% | 95.20% | 95.20% |
| Hair recall | 97.36% | 96.55% | 96.55% | 96.51% | 96.51% |
| Hair IoU | 83.51% | 91.20% | 91.20% | 92.03% | 92.03% |
| Bow precision | 31.13% | 64.82% | 64.64% | 67.80% | 67.82% |
| Bow recall | 24.75% | 47.92% | 44.67% | 58.35% | 55.11% |
| Bow IoU | 15.99% | 38.03% | 35.90% | 45.69% | 43.68% |
| Majority rendered bow coverage | 72.28% | 64.50% | 64.48% | 68.33% | 68.30% |
| Majority source dress pixels | 2,548 | 1,709 | 1,704 | 1,777 | 1,772 |
| Source-majority dress with matching final RGB | 1,892 | 1,146 | 1,165 | 1,241 | 1,255 |
| Majority source wedge skin | 1,279 | 449 | 449 | 449 | 449 |
| Face embedding cosine | .99471 | .99408 | .99389 | .99389 | .99374 |
| Median ownership + alpha time | — | 142 ms | 186 ms | 188 ms | 183 ms |

The combined dress leakage is 1.37% of the 128,914 evaluated dress pixels
versus 1.33% for frozen D. Largest connected upper/lower braid coverage
is 95.79% and 98.43% in the combined arm, versus 95.77% and 98.43% in D.
All protected face pixels match A exactly. Facial similarity and the 500 ms
overhead target pass. Hair and bow thresholds and the .1% dress leakage
threshold remain unmet. The combined photograph still shows missing ribbon,
detached fabric, lower braid contamination and residual chest skin. This
is a measured partial recovery with a contamination trade-off.

47 focused tests passed. Checked-garment and checked-bow fixtures retain the
previous opt-in result. New synthetic tests cover cross-layer dress transfer,
recovery of hair-claimed ribbon and weak skin rejection, skin veto at a
credible boundary, floral garment contact, fine-strand preservation and
enclosure with real hair openings. The supplied fixture semantics isolate the
ownership step; these tests do not measure parser robustness.

The evidence archive includes effective flags, SHA-256 hashes for source
and cached inputs, current local model weights and outputs, the checkpoint
diff, and the worktree diff relative to the packaged checkpoint. Cached
semantics were used directly. Only the already-established InsightFace
recognizer ran for evaluation. No production defaults or frozen cases changed.
