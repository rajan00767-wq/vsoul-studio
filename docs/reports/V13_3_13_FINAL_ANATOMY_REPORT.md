# V13.3.13 final PA_04 anatomy and matte

The experimental starting image is the byte-identical P2 stabilized
photograph from checkpoint 40b7513. The raw P2 mask and positive prompting
remain frozen. The final offline replay changes only the source RGB plate
on supported translucent hair. It retains the existing P2 anatomy and
ownership corrections and all effective garment, skin and joint alphas.

The photographed backdrop estimate is RGB (239, 238, 235) at 99.83%
sample agreement. The experiment inverts the observed mixture
`foreground = (source - (1 - matte) × source_backdrop) / matte` on a
local outer matte band. It requires a pre-existing hair claim, parser hair
support, translucent matte, an untouched source plate at that pixel, and
a plausible unmixed color under the source-adaptive interior hair
distribution. It excludes accessory, face, protected skin and garment.
There is no synthetic color plate, new coverage or cosmetic blur.

143 supported hair-edge pixels were unmixed. The comparison shows a
limited reduction in the pale outer outline; the unchanged validator
continues to report a white-edge halo at full resolution. Protected face
pixels match stabilized P2 exactly. The RGB operation changes no labelled
bow pixels and all three layer alpha arrays remain byte-identical.

The 154 unsupported trace pixels are still exact canvas RGB. Both parsers
label them background, none is labelled ear or raw hair, and all lie
outside the accepted quantitative domains. Source RGB is not uniformly
backdrop there (median 119, 106, 104.5); fine strands or ear-adjacent
mixed pixels may still be present. The largest connected trace component
contains 101 pixels near the upper side silhouette; five smaller
components lie along edge and ear-adjacent regions. Their causal final
color is absent source opacity, with zero source contribution, rather than
a source edge-color error. Parser agreement alone cannot resolve the
photographic boundary, so the experiment leaves their alpha unchanged.

The neck/collar boundary trace contains 1,284 pixels where the registered
garment crosses its majority threshold near protected neck skin. Mean
joint/skin/garment/background contribution is approximately
0.13%/60.11%/39.21%/0.55%. The contour follows the registered garment
in the actual RGB plates. Registration and natural occlusion are
inseparable at this boundary without better evidence. The neck-to-collar
handoff and tiny floral edge specks remain review items. The original
Porter-Duff coverage correction is unchanged.

| PA_04 measure | Final offline |
|---|---:|
| Raw bow precision / recall / IoU | 98.64% / 98.84% / 97.51% |
| Rendered bow majority coverage | 99.13% |
| Dress leakage | 121 / 128,914, or 0.094% |
| Facial similarity | 0.99339 |
| Hair precision / recall | 95.57% / 97.10% |
| Residual wedge score | 341 px |

Median offline anatomy, ownership, matte RGB, alpha preparation and
cached compositor blend times were approximately 8, 105, 32, 5 and
685 ms. These are measured stages over five samples. The historical
452 ms SAM warm measurement is carried as provenance only. Fresh
localization, presence and positive-only decode timings for the
transformed cases are reported separately.
