# V13.3.13 Configuration H hair refinement ablation

All four arms used one frozen registered garment, one cached Qwen candidate,
the same source semantics and source matte, and the same Porter-Duff blending.
The archived evidence lacked the detailed preblend inputs, so the existing
semantic models were run once on the source and cached candidate to reconstruct
them. No diffusion or new model ran. The resulting A composite matches
archived Configuration H byte for byte, and the frozen layer replay produces
the same RGB. A uses unchanged H, B applies local hair-boundary refinement,
C resolves independent ownership, and D combines the rules with source-alpha
guards. These arm letters describe within-H experiments.

| Metric | A | B | C | D |
|---|---:|---:|---:|---:|
| Hair precision | 85.45% | 85.51% | 94.27% | 94.27% |
| Hair recall | 97.36% | 97.36% | 96.55% | 96.55% |
| Hair IoU | 83.51% | 83.57% | 91.20% | 91.20% |
| Bow ownership precision | 31.13% | 31.13% | 64.82% | 64.82% |
| Bow ownership recall | 24.75% | 24.75% | 47.92% | 47.92% |
| Bow ownership IoU | 15.99% | 15.99% | 38.03% | 38.03% |
| Bow rendered coverage | 72.28% | 71.71% | 64.69% | 64.50% |
| Evaluated dress with majority source contribution | 2,548 | 2,540 | 1,734 | 1,709 |
| Source-majority dress matching final RGB | 1,892 | 1,881 | 1,146 | 1,146 |
| Evaluated wedge skin with majority source contribution | 1,279 | 1,279 | 449 | 449 |
| Facial embedding cosine | 0.99471 | 0.99463 | 0.99430 | 0.99408 |

The dress leakage denominator is 128,914 accepted dress pixels after masking
ambiguous and contested areas. Within that domain A assigns 1,439 pixels to
hair only, 239 to accessories only, and 889 to both. D assigns 162 to hair only,
1,581 to accessories only, and zero to both. Ownership and rendered pixels
differ because of alpha feathering. Source-majority counts use the effective
joint plus visible-skin Porter-Duff weight. The RGB match also requires a
maximum channel difference of at most 8 from the actual source-layer RGB.
No pink classifier is used. D reduces source-majority dress leakage from
1.98% to 1.33%. The wedge counts apply only within the evaluated skin region
over the registered replacement garment. The chosen garment alpha defines
that domain, so the count is an occlusion diagnostic.

The largest retained connected region accounts for 95.81% of the annotated
upper braid and 99.07% of the lower braid in A, compared with 95.77% and
98.43% in D. This metric captures usable coverage and fragmentation jointly.
The photographs show reduced wedge skin but remaining fragments and lost bow
fabric. Hair precision/recall, bow precision/recall/IoU, 0.1% dress leakage,
and artifact-free photographic targets remain unmet. Facial identity passes
0.98 in all four arms.

On five runs per arm, median ownership plus alpha preparation overhead was
about 130 ms for D and remained below 500 ms. Raw timings are in metrics.json.
The 27 positive, negative, and perturbed fixtures include hair-color variants,
a thin braid with a one-pixel strand, strong side lighting and floral fabric.
All preserve the fixture hair masks under the supplied synthetic semantics.
The checked negative improves from 870 forbidden pixels to zero with the
opt-in stage, and the checked positive retains all 3,077 annotated bow pixels.
These fixture experiments isolate ownership behavior and cannot establish
segmentation robustness under those conditions.

The focused regression run executed 49 tests with 47 passes. The two existing
discovery-only checked-garment failures remain, independently of the new
experimental compositor route. The new tests verify checked pattern
preservation, skin rejection through the blurred alphas, and opt-in compositor
behavior with facial RGB parity. Neither production flags nor frozen cases
were changed or executed.
